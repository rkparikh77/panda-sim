import mujoco
import numpy as np
import pytest

from panda_sim.__main__ import make_control
from panda_sim.baseline import BaselineStacker
from panda_sim.env import ACC_MAX, MAX_JOINT_STEP, StackEnv, run_episode
from panda_sim.kin import Kin, down_rot
from panda_sim.scene import (BLOCK_SPACING, HOME_Q, MAX_REACH, OBSTACLE_CLEARANCE, SceneConfig, _layout, _rect_dist,
                             make_scene)


def test_scene_is_reproducible_from_seed():
    a, b, c = (StackEnv(SceneConfig(seed=s)) for s in (7, 7, 8))
    assert np.array_equal(a.data.qpos, b.data.qpos)
    assert np.array_equal(a.obs()["obstacle_pos"], b.obs()["obstacle_pos"])
    assert np.array_equal(a.scene.block_half, b.scene.block_half)
    assert not np.array_equal(a.data.qpos, c.data.qpos)


@pytest.mark.parametrize("seed", range(10))
def test_layout_keeps_blocks_reachable_and_clear(seed):
    cfg = SceneConfig(seed=seed, n_blocks=4)
    boxes, goal, blocks, half, _ = _layout(cfg)
    assert len(blocks) == 4 and max(half) <= 0.03  # fits the 8 cm gripper opening
    for i, p in enumerate(blocks):
        assert np.linalg.norm(p) <= MAX_REACH
        assert all(np.linalg.norm(p - q) >= BLOCK_SPACING for q in blocks[:i])
        for pos, yaw, size in boxes:
            assert _rect_dist(p, (pos[0], pos[1], yaw, size[0], size[1])) >= OBSTACLE_CLEARANCE - 1e-9


def test_scene_config_varies_the_scene():
    s = make_scene(SceneConfig(seed=1, n_blocks=5, obstacles=()))
    assert len(s.block_half) == 5 and not s.obstacle_boxes
    assert sorted(s.order, key=lambda i: -s.block_half[i]) == s.order  # largest block at the bottom
    with pytest.raises(ValueError):
        make_scene(SceneConfig(obstacles=("moat",)))


@pytest.mark.parametrize("pos,yaw", [((0.4, -0.2, 0.05), 1.0), ((0.6, 0.2, 0.3), 2.2), ((0.35, 0.0, 0.15), np.pi / 2)])
def test_ik_reaches_target(pos, yaw):
    kin = Kin(make_scene(SceneConfig(obstacles=())))
    q = kin.ik(np.array(pos), yaw, HOME_Q)
    assert q is not None
    p, R = kin.fk(q)
    assert np.linalg.norm(p - pos) < 1e-3
    assert np.allclose(R, down_rot(yaw), atol=1e-3)
    assert np.all(q >= kin.lo) and np.all(q <= kin.hi)


def test_ik_reports_unreachable_target():
    kin = Kin(make_scene(SceneConfig(obstacles=())))
    assert kin.ik(np.array([1.5, 0.0, 0.2]), np.pi / 2, HOME_Q) is None


def test_collision_checker_sees_obstacles_and_carried_block():
    scene = make_scene(SceneConfig(seed=3, obstacles=("box",)))
    kin = Kin(scene)
    assert not kin.in_collision(HOME_Q)
    pos, _, size = scene.obstacle_boxes[0]
    q_inside = kin.ik(np.array(pos), np.pi / 2, HOME_Q)  # grasp point at the centre of the box
    assert kin.in_collision(q_inside)
    # hand 10 cm above the box is clear, but not while carrying a block that hangs 9 cm below the grasp point
    q_above = kin.ik(np.array(pos) + [0, 0, size[2] + 0.10], np.pi / 2, HOME_Q)
    assert not kin.in_collision(q_above)
    assert kin.in_collision(q_above, held=(0, np.array([0, 0, 0.09]), np.eye(3)))
    assert not kin.in_collision(q_above)  # the carried pose does not leak into later checks


def test_planner_routes_around_a_shelf():
    scene = make_scene(SceneConfig(seed=0, obstacles=("shelf",)))
    kin = Kin(scene, seed=0)
    cx, cy, yaw = np.mean([b[0][0] for b in scene.obstacle_boxes]), np.mean([b[0][1] for b in scene.obstacle_boxes]), \
        scene.obstacle_boxes[0][1]
    normal = np.array([-np.sin(yaw), np.cos(yaw)])  # through the open faces of the shelf
    ends = [kin.ik(np.array([*(np.array([cx, cy]) + s * 0.22 * normal), 0.08]), np.pi / 2, HOME_Q) for s in (-1, 1)]
    assert all(q is not None and not kin.in_collision(q) for q in ends)
    assert not kin.edge_free(*ends)  # the straight joint-space line hits the shelf
    path = kin.plan(*ends)
    assert path is not None and len(path) > 2
    assert np.array_equal(path[0], ends[0]) and np.array_equal(path[-1], ends[1])
    assert all(kin.edge_free(a, b) for a, b in zip(path[:-1], path[1:]))


def _stack_blocks(env):
    s, z = env.scene, 0.0
    for i in s.order:
        a, h = s.block_q[i], s.block_half[i]
        env.data.qpos[a:a + 7] = [s.goal[0], s.goal[1], z + h, 1, 0, 0, 0]
        z += 2 * h
    mujoco.mj_forward(env.model, env.data)


def test_success_check():
    env = StackEnv(SceneConfig(seed=2))
    assert not env.stacked()  # blocks start scattered
    _stack_blocks(env)
    assert env.stacked() and env.success()
    env.collision_steps = 1
    assert env.stacked() and not env.success()  # a stack built by hitting an obstacle does not count
    env.collision_steps = 0
    top = env.scene.block_q[env.scene.order[-1]]
    env.data.qpos[top] += 0.03  # top block 3 cm off centre: outside the 2 cm tolerance
    mujoco.mj_forward(env.model, env.data)
    assert not env.stacked()


def test_stack_must_survive_settling():
    env = StackEnv(SceneConfig(seed=2))
    _stack_blocks(env)
    top = env.scene.block_q[env.scene.order[-1]]
    env.data.qpos[top] += 0.019  # inside tolerance now, but only barely balanced
    env.data.qvel[env.scene.block_v[env.scene.order[-1]]] = 1.0  # and moving
    mujoco.mj_forward(env.model, env.data)
    assert not env.stacked()


def test_contact_with_obstacle_is_counted():
    env = StackEnv(SceneConfig(seed=3, obstacles=("box",)))
    pos, _, size = env.scene.obstacle_boxes[0]
    a = env.scene.block_q[0]
    env.data.qpos[a:a + 3] = [pos[0], pos[1], 2 * size[2] + env.scene.block_half[0]]  # a block sitting on the box
    env.step(np.array([*HOME_Q, 1.0]))
    assert env.collision_steps == 1 and env.collided == {("block0", "obstacle0")}


def test_far_joint_target_is_rate_limited():
    env = StackEnv(SceneConfig(obstacles=()))
    target = HOME_Q + 1.0
    env.step(np.array([*target, 1.0]))
    assert np.allclose(env.data.ctrl[:7], HOME_Q + MAX_JOINT_STEP)


class LiftPolicy:
    """A user policy written against the public interface only: end-effector commands, 5 cm up."""

    def __call__(self, obs):
        if obs["t"] == 0:
            self.target = obs["ee_pos"] + [0, 0, 0.05]
        if obs["t"] > 2.0:
            return None
        return {"pos": self.target, "yaw": np.pi / 2, "grip": 0.0}


def test_custom_policy_plugs_in():
    env, policy = StackEnv(SceneConfig(seed=5)), LiftPolicy()
    z0 = env.obs()["ee_pos"][2]
    result = run_episode(env, policy)
    obs = env.obs()
    assert abs(obs["ee_pos"][2] - (z0 + 0.05)) < 2e-3
    assert obs["grip_width"] < 0.002  # gripper closed as commanded
    assert not result["success"] and result["collision_steps"] == 0
    assert {"q", "dq", "block_pos", "block_quat", "block_half", "goal", "order", "obstacle_pos", "obstacle_half",
            "obstacle_yaw", "ee_quat", "grip_width"} <= obs.keys()


def test_baseline_stacks_blocks_around_obstacles():
    result = run_episode(StackEnv(SceneConfig(seed=0)), BaselineStacker())
    assert result["success"] and result["collision_steps"] == 0


def test_baseline_reports_failure_instead_of_hitting_things():
    env = StackEnv(SceneConfig(seed=0, obstacles=("shelf",)))
    under_shelf = env.scene.obstacle_boxes[2][0][:2]  # xy of the shelf's middle board
    a = env.scene.block_q[env.scene.order[0]]
    env.model.key_qpos[0, a:a + 2] = under_shelf  # no top-down grasp can reach a block in there
    policy = BaselineStacker()
    result = run_episode(env, policy)
    assert not result["success"] and result["collision_steps"] == 0 and policy.failure


def test_unreachable_end_effector_target_is_reported():
    env = StackEnv(SceneConfig(obstacles=()))
    assert env.step({"pos": [0.5, 0.0, 0.3]})["ik_ok"]  # yaw left out: home yaw, so the wrist does not turn
    assert abs(env.data.ctrl[6] - HOME_Q[6]) < 0.01
    assert not env.step({"pos": [2.0, 0.0, 0.2]})["ik_ok"]
    assert env.step(np.array([*HOME_Q, 1.0]))["ik_ok"]


def test_viewer_loop_stacks_and_restarts_after_a_plain_reset(capsys):
    env = StackEnv(SceneConfig(seed=2))
    mujoco.set_mjcb_control(make_control(env, BaselineStacker()))
    try:
        for attempt in range(2):
            while env.data.time < 30 and "seed" not in capsys.readouterr().out:
                for _ in range(500):
                    mujoco.mj_step(env.model, env.data)
            assert env.success(), f"episode {attempt}"
            mujoco.mj_resetData(env.model, env.data)  # what the viewer's Reset button does: arm at all zeros
    finally:
        mujoco.set_mjcb_control(None)


def test_randomize_changes_physics_but_not_layout_and_is_reproducible():
    plain, a, b, c = (make_scene(SceneConfig(seed=s, randomize=r)) for s, r in ((4, False), (4, True), (4, True), (5, True)))
    assert plain.obstacle_boxes == a.obstacle_boxes and np.array_equal(plain.model.key_qpos, a.model.key_qpos)
    assert np.array_equal(a.physics["block_mass"], b.physics["block_mass"]) and a.physics["grip_stiffness"] == b.physics["grip_stiffness"]
    assert not np.array_equal(a.physics["block_mass"], c.physics["block_mass"])
    body, geom = a.model.body("block0").id, a.model.geom("block0").id
    assert a.model.body_mass[body] == pytest.approx(a.physics["block_mass"][0]) and a.model.body_mass[body] != 0.08
    assert a.model.geom_friction[geom, 0] == a.physics["block_friction"][0]
    assert a.model.actuator_biasprm[7, 1] == pytest.approx(plain.model.actuator_biasprm[7, 1] * a.physics["grip_stiffness"])
    assert plain.model.body_mass[body] == pytest.approx(0.08) and plain.model.geom_friction[geom, 0] == 1.0


def test_limit_logger_flags_a_violent_command_and_passes_a_still_arm():
    env = StackEnv(SceneConfig(obstacles=()))
    for _ in range(25):
        env.step(np.array([*HOME_Q, 1.0]))
    assert max(env.limit_peaks.values()) < 1  # holding still is inside every limit
    for _ in range(25):
        env.step(np.array([HOME_Q[0] + 2.0, *HOME_Q[1:], 1.0]))  # rate limit allows 2.5 rad/s; the arm's limit is 2.175
    assert env.limit_peaks["vel"] > 1 and env.limit_peaks["acc"] > 1
    assert env.result(0)["limit_peaks"] == env.limit_peaks
    env.reset()
    assert max(env.limit_peaks.values()) == 0


def test_joint_command_ramps_within_a_control_step():
    env = StackEnv(SceneConfig(obstacles=()))
    env.apply(np.array([HOME_Q[0] + 1.0, *HOME_Q[1:], 1.0]))
    env.pre_step()
    assert env.data.ctrl[0] == pytest.approx(MAX_JOINT_STEP / env.substeps)  # a tenth of the step, not all at once


@pytest.mark.parametrize("tilt", [0.5, -0.9])
def test_ik_reaches_leaned_grasp(tilt):
    kin = Kin(make_scene(SceneConfig(obstacles=())))
    pos, yaw = np.array([0.5, 0.1, 0.1]), 1.2
    q = kin.ik(pos, yaw, HOME_Q, tilt)
    p, R = kin.fk(q)
    assert np.linalg.norm(p - pos) < 1e-3 and np.allclose(R, down_rot(yaw, tilt), atol=1e-3)
    assert np.allclose(R[:, 1], down_rot(yaw)[:, 1], atol=1e-3)  # finger axis unchanged: pads stay on the same faces
    assert R[2, 2] == pytest.approx(-np.cos(tilt), abs=1e-3)  # approach direction leans by `tilt` from vertical


def test_baseline_leans_the_gripper_when_top_down_is_blocked():
    policy = BaselineStacker()
    result = run_episode(StackEnv(SceneConfig(seed=5)), policy)  # top-down only: no grasp for one block
    assert result["success"] and result["collision_steps"] == 0
    assert any(t != 0 for t in policy.tilts)
    easy = BaselineStacker()
    run_episode(StackEnv(SceneConfig(seed=0)), easy)
    assert easy.tilts == [0, 0, 0]  # top-down is kept wherever it works


def test_logged_acceleration_is_the_realised_change_in_velocity():
    env = StackEnv(SceneConfig(obstacles=()))
    env.apply(np.array([*(HOME_Q + 0.05), 1.0]))
    worst, raw = 0.0, 0.0
    for _ in range(env.substeps):
        before = env.data.qvel[:7].copy()
        env.pre_step()
        mujoco.mj_step(env.model, env.data)
        env.track_limits()
        worst = max(worst, (np.abs(env.data.qvel[:7] - before) / env.model.opt.timestep / ACC_MAX).max())
        raw = max(raw, (np.abs(env.data.qacc[:7]) / ACC_MAX).max())
    assert env.limit_peaks["acc"] == pytest.approx(worst)
    assert raw > 1.5 * worst  # data.qacc overstates it under the implicit integrator, which is why it is not used


def test_observed_hand_position_matches_the_observed_joints_while_moving():
    env = StackEnv(SceneConfig(seed=0))
    obs = env.reset()
    for _ in range(5):
        obs = env.step(np.array([*(obs["q"] + 0.05), 1.0]))
    assert np.abs(obs["dq"]).max() > 0.2  # the arm is moving
    assert np.allclose(obs["ee_pos"], Kin(env.scene).fk(obs["q"])[0], atol=1e-6)
