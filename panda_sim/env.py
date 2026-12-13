"""Stacking environment: observations in, joint or end-effector commands out."""
import mujoco
import numpy as np

from .kin import Kin
from .scene import SceneConfig, make_scene

XY_TOL, Z_TOL, REST_SPEED = 0.02, 0.01, 0.05  # success tolerances (m, m, m/s)
MAX_JOINT_STEP = 0.05  # rad per control step: the servos are stiff, so far targets are rate-limited
# Joint-space limits published for the Panda (FER): https://frankarobotics.github.io/docs/robot_specifications.html
VEL_MAX = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])  # rad/s
ACC_MAX = np.array([15, 7.5, 10, 12.5, 15, 20, 20])  # rad/s^2
TAU_MAX = np.array([87, 87, 87, 87, 12, 12, 12])  # Nm


class StackEnv:
    """Control runs at 50 Hz (10 physics steps of 2 ms per `step`).

    An action is either
      * an array of 8: seven joint position targets (rad) and the gripper opening in [0, 1], or
      * a dict {"pos": xyz, "yaw": rad, "grip": [0, 1]}: a top-down grasp-point target, solved with IK
        (yaw defaults to the home yaw, pi/2; obs["ik_ok"] says whether the last target was reachable).
    """

    def __init__(self, cfg: SceneConfig = SceneConfig(), substeps=10):
        self.cfg, self.substeps = cfg, substeps
        self.scene = make_scene(cfg)
        self.model = self.scene.model
        self.dt = self.model.opt.timestep * substeps
        self.kin = Kin(self.scene, cfg.seed)  # for end-effector actions
        self.data = mujoco.MjData(self.model)
        self.reset()

    def reset(self):
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)  # in place, so an attached viewer keeps its data
        self.begin()
        mujoco.mj_forward(self.model, self.data)
        return self.obs()

    def begin(self):
        """Start-of-episode bookkeeping, separate from reset so the viewer can restart an episode itself."""
        self.collision_steps = 0  # control steps with the arm or a block touching an obstacle (or the arm the table)
        self.collided = set()  # names of the geom pairs involved
        self.limit_peaks = dict.fromkeys(("pos", "vel", "acc", "torque"), 0.0)  # worst value / limit; over 1 is out
        self._ramp = np.zeros(7)
        self._last_vel = np.zeros(7)
        self.ik_ok = True  # False after an end-effector action whose target IK could not reach (the arm holds)

    def obs(self):
        s, d = self.scene, self.data
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, d.site_xmat[s.site])
        pos = np.array([d.qpos[a:a + 3] for a in s.block_q])
        return {
            "t": d.time, "ik_ok": self.ik_ok,
            "q": d.qpos[s.arm_q].copy(), "dq": d.qvel[s.arm_v].copy(),
            "grip_width": float(d.qpos[s.finger_q].sum()),
            "ee_pos": d.site_xpos[s.site].copy(), "ee_quat": quat,
            "block_pos": pos, "block_quat": np.array([d.qpos[a + 3:a + 7] for a in s.block_q]),
            "block_half": s.block_half.copy(),
            "goal": s.goal.copy(), "order": list(s.order),  # stack at goal, in this order bottom to top
            "obstacle_pos": np.array([b[0] for b in s.obstacle_boxes]).reshape(-1, 3),
            "obstacle_yaw": np.array([b[1] for b in s.obstacle_boxes]),
            "obstacle_half": np.array([b[2] for b in s.obstacle_boxes]).reshape(-1, 3),
        }

    def apply(self, action):
        """Writes an action to the actuators without stepping physics."""
        s, d = self.scene, self.data
        if isinstance(action, dict):
            q = self.kin.ik(np.asarray(action["pos"], float), action.get("yaw", np.pi / 2), d.qpos[s.arm_q])
            self.ik_ok = q is not None
            q = d.ctrl[:7] if q is None else q  # unreachable target: hold
            grip = action.get("grip", 1.0)
        else:
            q, grip, self.ik_ok = np.asarray(action[:7], float), action[7], True
        # ramp to the target over the coming physics steps: a 50 Hz staircase into the stiff servos is a torque
        # jolt at every control tick, far over the arm's acceleration limit
        self._ramp = np.clip(q - d.ctrl[:7], -MAX_JOINT_STEP, MAX_JOINT_STEP) / self.substeps
        d.ctrl[7] = 255 * float(np.clip(grip, 0, 1))

    def pre_step(self):
        """Call before every physics step: advances the joint command along its ramp."""
        self.data.ctrl[:7] += self._ramp

    def step(self, action):
        self.apply(action)
        hit = False
        for _ in range(self.substeps):
            self.pre_step()
            mujoco.mj_step(self.model, self.data)
            hit |= self._check_contacts()
            self.track_limits()
        self.collision_steps += hit
        # mj_step leaves positions of bodies and sites as they were before its last integration: bring them up to date
        mujoco.mj_kinematics(self.model, self.data)
        return self.obs()

    def _check_contacts(self):
        s, hit = self.scene, False
        for c in self.data.contact[:self.data.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            k = sorted((s.kind[g1], s.kind[g2]))
            arm_on_table = k == [0, 1] and not (g1 in s.link0_geoms or g2 in s.link0_geoms)
            if k in ([1, 3], [2, 3]) or arm_on_table:
                self.collided.add(tuple(sorted((self._name(g1), self._name(g2)))))
                hit = True
        return hit

    def track_limits(self):
        """Updates the peak joint position, velocity, acceleration and torque, each as a fraction of its limit."""
        s, d, m = self.scene, self.data, self.model
        lo, hi = m.jnt_range[m.dof_jntid[s.arm_v]].T
        now = {"pos": np.abs(d.qpos[s.arm_q] - (lo + hi) / 2) / ((hi - lo) / 2),
               "vel": np.abs(d.qvel[s.arm_v]) / VEL_MAX,
               # the change in velocity over the step. Not data.qacc: under the implicit integrator that is the
               # acceleration before the servo's velocity damping is applied, several times the realised value
               "acc": np.abs(d.qvel[s.arm_v] - self._last_vel) / m.opt.timestep / ACC_MAX,
               # what the motors supply: the servo torque plus the gravity compensation
               "torque": np.abs(d.qfrc_actuator[s.arm_v] + d.qfrc_gravcomp[s.arm_v]) / TAU_MAX}
        self._last_vel = d.qvel[s.arm_v].copy()
        for k, v in now.items():
            self.limit_peaks[k] = max(self.limit_peaks[k], float(v.max()))

    def _name(self, g):
        return self.model.geom(g).name or self.model.body(self.model.geom_bodyid[g]).name

    def stacked(self):
        """All blocks at the goal in `order`, each within tolerance of its slot, at rest and released."""
        s, d = self.scene, self.data
        z = 0.0
        for i in s.order:
            a, h = s.block_q[i], s.block_half[i]
            want = np.array([s.goal[0], s.goal[1], z + h])
            if (np.linalg.norm(d.qpos[a:a + 2] - want[:2]) > XY_TOL or abs(d.qpos[a + 2] - want[2]) > Z_TOL
                    or np.linalg.norm(d.qvel[s.block_v[i]:s.block_v[i] + 3]) > REST_SPEED):
                return False
            z += 2 * h
        held = any(sorted((s.kind[c.geom1], s.kind[c.geom2])) == [1, 2] for c in d.contact[:d.ncon])
        return not held

    def success(self):
        return self.stacked() and self.collision_steps == 0

    def result(self, steps):
        return {"seed": self.cfg.seed, "success": self.success(), "stacked": self.stacked(),
                "collision_steps": self.collision_steps, "collided": sorted(self.collided), "steps": steps,
                "limit_peaks": dict(self.limit_peaks)}


def run_episode(env, policy, max_steps=4000, on_step=None):
    """Runs `policy(obs) -> action` until it returns None (done) or max_steps, lets things settle, then scores."""
    obs = env.reset()
    if hasattr(policy, "reset"):
        policy.reset(env)
    steps = 0
    for steps in range(1, max_steps + 1):
        action = policy(obs)
        if action is None:
            break
        obs = env.step(action)
        if on_step:
            on_step(env)
    hold = np.array([*env.data.ctrl[:7], env.data.ctrl[7] / 255])
    for _ in range(50):  # one second to settle, so a block still falling or still held does not pass
        env.step(hold)
        if on_step:
            on_step(env)
    return env.result(steps)
