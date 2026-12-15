import numpy as np

from panda_sim.push import analytical, arrays, candidates, chase, episode, gap, physics_only, trial
from panda_sim.scene import ROD_RADIUS

H = 0.025


def _push(offset, travel=0.03):
    """Rod path against the -x face of a block at the origin, from 5 mm clear, moving in +x."""
    x0 = -H - ROD_RADIUS - 0.005
    return np.array([[x0 + travel * k / 10, offset] for k in range(11)])


def test_analytical_centre_push_moves_the_block_with_the_rod_without_turning():
    x, y, yaw = analytical(H, [0, 0, 0], _push(0.0))
    assert abs(x - 0.025) < 1e-3 and abs(y) < 1e-6 and abs(yaw) < 1e-6


def test_analytical_offset_push_turns_the_block_and_mirrors():
    up, down = analytical(H, [0, 0, 0], _push(0.015)), analytical(H, [0, 0, 0], _push(-0.015))
    assert up[2] < -0.02  # pushed in +x above the centre: turns clockwise
    assert np.allclose(up * [1, -1, -1], down, atol=1e-9)


def test_analytical_leaves_an_untouched_block_alone():
    assert np.allclose(analytical(H, [0, 0, 0], _push(0.0, travel=0.004)), [0, 0, 0])


def test_episode_pushes_the_block_and_the_analytical_model_is_close():
    row = episode(1200)
    X, Y, A = arrays(row[None])
    moved = np.linalg.norm(Y[0, :2])
    assert row.shape == (91,) and moved > 0.005
    assert np.linalg.norm(A[0, :2] - Y[0, :2]) < 0.5 * moved
    assert np.array_equal(row, episode(1200))  # same seed, same push


def test_planning_trial_contains_the_push_that_made_the_target():
    pushes, X, y, A, before, target = candidates(1201, n=3)
    assert len(pushes) == 4 and X.shape == (4, 5) and A.shape == (4, 3)
    assert np.array_equal(episode(1201, push=pushes[0]), episode(1201))  # first candidate: the episode's own push
    assert np.allclose(episode(1201)[6:9], target)
    other = episode(1201, push=pushes[1])
    assert np.allclose(other[3:6], before) and not np.allclose(other[6:9], target, atol=1e-4)
    # the model inputs of the first candidate, built from the commanded path, match those of the measured path
    assert np.allclose(X[0], arrays(episode(1201)[None])[0][0], atol=1e-3)


def test_gap_treats_quarter_turns_of_the_cube_as_the_same_pose():
    d, turn = gap(np.array([0.5, 0.0, 0.1]), np.array([0.53, 0.04, 0.1 + np.pi / 2 - 0.02]))
    assert abs(d - 0.05) < 1e-9 and abs(turn - 0.02) < 1e-9


def test_multi_push_trial_moves_the_block_toward_its_target_and_repeats():
    start, target = trial(1450)
    assert 0.06 <= np.linalg.norm(start[:2] - target[:2]) <= 0.15
    run = chase(1450, physics_only, n=40, budget=2)
    assert run["pushes"] == 2 and len(run["trace"]) == 3 and run["end"] == "budget"
    assert abs(run["trace"][0][0] - 1000 * gap(start, target)[0]) < 1e-6
    assert run["trace"][2][0] < run["trace"][1][0] < run["trace"][0][0] - 5  # each push closes the distance
    assert run == chase(1450, physics_only, n=40, budget=2)


def test_blind_multi_push_plans_from_its_own_predictions():
    seen, blind = chase(1450, physics_only, n=40, budget=3), chase(1450, physics_only, n=40, budget=3, blind=True)
    assert seen["trace"][1] == blind["trace"][1]  # the first push is planned from the same known start
    assert blind["end"] in ("budget", "collided", "stalled", "stopped") and blind["trace"] != seen["trace"]


def test_blind_trial_ends_when_the_rod_would_start_inside_the_block_and_friction_matters():
    run = chase(1456, physics_only, n=40, blind=True)
    assert run["end"] == "collided" and len(run["trace"]) == run["pushes"] + 1
    slippery = chase(1456, physics_only, mu=0.25, n=40, budget=1)
    assert slippery["trace"][0] == run["trace"][0] and slippery["trace"][1] != run["trace"][1]  # same push, other table
