"""Baseline stacker: top-down or leaned grasps with IK, straight-line approaches, collision-checked transits."""
import numpy as np

from .kin import Kin, down_rot
from .scene import HOME_Q

SPEED = 0.02  # rad per control step along a path
HOVER = 0.12  # metres back from a block or the stack, along the approach direction, before closing in
TILTS = (0.0, 0.5, -0.5, 0.9, -0.9)  # rad the gripper leans from vertical; top-down is tried first


def _upright(tilt):
    """Rotation of an upright cube in the frame of a gripper leaned by `tilt` (up to the cube's symmetries)."""
    return down_rot(0.0, tilt).T @ down_rot(0.0)


def _quat_yaw(q):
    return np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))


class BaselineStacker:
    """A policy: call it with an observation, get an 8-vector action, or None when finished or stuck."""

    def reset(self, env):
        self.kin = Kin(env.scene, env.cfg.seed)
        self.q = None  # last commanded arm configuration
        self.failure = None
        self.tilts = []  # lean used for each block picked so far
        self.active, self.phase = None, None
        self.gen = self._run()

    def __call__(self, obs):
        self.obs = obs
        if self.q is None:
            self.q = obs["q"].copy()
        return next(self.gen, None)

    def _run(self):
        top = self.obs["goal"][2]
        for i in self.obs["order"]:
            o = self.obs
            self.active, self.phase = i, "transit"  # read by the data logger in learn.py
            self.kin.set_blocks(o["block_pos"], o["block_quat"])
            h, pos = o["block_half"][i], o["block_pos"][i]
            place = np.array([o["goal"][0], o["goal"][1], top + h + 0.003])
            found = self._grasp_plan(i, pos, place, _quat_yaw(o["block_quat"][i]))
            if found is None:
                self.failure = f"no collision-free grasp for block {i}"
                return
            yaw, tilt, down, place_down = found
            self.tilts.append(tilt)
            if not (yield from self._transit(down[0], None, 1.0)):
                return
            self.phase = "approach"
            yield from self._follow(down, 1.0)
            self.phase = "grasp"
            yield from self._hold(0.0, 25)
            self.phase = "lift"
            yield from self._follow(down[::-1], 0.0)
            self.phase = "carry"
            held = (i, down_rot(yaw, tilt).T @ (self.obs["block_pos"][i] - self.obs["ee_pos"]), _upright(tilt))
            self.kin.set_blocks(self.obs["block_pos"], self.obs["block_quat"])
            if not (yield from self._transit(place_down[0], held, 0.0)):
                return
            self.phase = "lower"
            yield from self._follow(place_down, 0.0)
            self.phase = "release"
            yield from self._hold(1.0, 20)
            self.phase = "retreat"
            yield from self._follow(place_down[::-1], 1.0)
            top += 2 * h

    def _grasp_plan(self, i, pos, place, block_yaw):
        """Finds a gripper yaw, lean and arm posture whose approaches to the block and to the stack are collision-free.

        Returns (yaw, tilt, joint path hover->block, joint path hover->stack), or None.
        """
        base = (block_yaw - np.pi / 4) % (np.pi / 2) + np.pi / 4  # a cube has four grasp yaws; start nearest home
        # the arm is redundant: other IK seeds give other elbow postures, which may clear an obstacle the first hits
        seeds = [self.q] + [np.clip(HOME_Q + self.kin.rng.uniform(-0.8, 0.8, 7), self.kin.lo, self.kin.hi)
                            for _ in range(8)]
        for tilt in TILTS:
            for seed in seeds:
                for yaw in (base, base + np.pi / 2, base - np.pi / 2):
                    # close in on the block along the gripper axis, so the fingers straddle it; lower it onto
                    # the stack vertically, so a leaned gripper does not drag it across the block below
                    down = self._descent(i, pos, yaw, tilt, seed, -down_rot(yaw, tilt)[:, 2])
                    place_down = down and self._descent(i, place, yaw, tilt, down[0], np.array([0, 0, 1.0]))
                    if place_down:
                        return yaw, tilt, down, place_down
        return None

    def _descent(self, i, target, yaw, tilt, seed, back):
        """Joint path for a straight approach to `target` from HOVER away in direction `back`, in 1 cm IK steps;
        None if blocked."""
        path, q = [], seed
        for z in np.linspace(HOVER, 0, 13):
            q = self.kin.ik(target + back * z, yaw, q, tilt)
            # near the bottom the block rests on the table or the stack, so only the arm is checked there
            carried = {"held": (i, np.zeros(3), _upright(tilt))} if z * back[2] > 0.025 else {"ignore": i}
            if q is None or self.kin.in_collision(q, **carried):
                return None
            path.append(q)
        return path

    def _transit(self, q_goal, held, grip):
        path = self.kin.plan(self.q, q_goal, held)
        if path is None:
            self.failure = "planner found no collision-free path"
            return False
        for q in path[1:]:  # come to rest at every waypoint: the servos lag the command by up to 0.1 rad at speed,
            yield from self._follow([q], grip)  # and sweeping through a corner cuts it, into what the plan avoided
        # Tried: sweep when the lag-predicted path is collision-free. 200 seeds: still 0 collisions, 1.8% fewer steps,
        # but 1.72x the acceleration limit at the corners (docs/RESULTS_harder_task.md). Not worth it without blending.
        return True

    def _follow(self, path, grip):
        pts = np.array([self.q, *path])
        d = np.r_[0, np.cumsum(np.abs(np.diff(pts, axis=0)).max(axis=1))]  # distance along the path, rad
        n = max(1, int(np.ceil(1.5 * d[-1] / SPEED)))  # smoothstep peaks at 1.5x the mean speed
        for k in range(1, n + 1):
            t = k / n
            s = d[-1] * t * t * (3 - 2 * t)  # ease in and out: a jerk at the start makes a carried block slip
            self.q = np.array([np.interp(s, d, pts[:, j]) for j in range(7)])
            yield np.array([*self.q, grip])
        for _ in range(100):  # the servos lag the command by about 0.1 s: wait until the arm has arrived
            if np.abs(self.obs["q"] - self.q).max() < 0.003 and np.abs(self.obs["dq"]).max() < 0.02:
                break
            yield np.array([*self.q, grip])

    def _hold(self, grip, steps):
        for _ in range(steps):
            yield np.array([*self.q, grip])
