import numpy as np
import pytest

from panda_sim import learn
from panda_sim.env import StackEnv
from panda_sim.kin import Kin
from panda_sim.scene import HOME_Q, SceneConfig


@pytest.fixture(scope="module")
def logged():
    return learn.collect([160], False)


@pytest.fixture(scope="module")
def kin():
    return Kin(StackEnv(SceneConfig(seed=0)).scene)


def test_log_has_every_phase_in_order_for_each_block(logged):
    assert logged["seg"].max() == 3  # three blocks handled
    for seg in (1, 2, 3):
        phases = logged["phase"][logged["seg"] == seg]
        assert np.all(np.diff(phases) >= 0) and set(phases) == set(range(8))
    held = logged["grip"]
    assert held[logged["phase"] == learn.PHASES.index("carry")].all()
    assert not held[logged["phase"] == learn.PHASES.index("transit")].any()


def test_targets_reproduce_the_next_logged_state(logged):
    idx, Y = learn.targets(logged)
    assert np.all(logged["seg"][idx] == logged["seg"][idx + 1])  # never across a change of block
    k = len(idx) // 2
    assert np.allclose(logged["p"][idx[k]] + Y[k, 16:19], logged["p"][idx[k] + 1])
    assert np.allclose(learn._expm(Y[k, 19:22]) @ logged["R"][idx[k]], logged["R"][idx[k] + 1], atol=1e-9)
    assert learn._features_of(logged, idx).shape == (len(idx), 42) and Y.shape == (len(idx), 28)


def test_support_height():
    pos = np.array([[0.5, 0.0, 0.07], [0.5, 0.01, 0.025], [0.7, 0.3, 0.02]])
    half = np.array([0.02, 0.025, 0.02])
    assert learn.support_z(pos, half, 0) == pytest.approx(0.05)  # block 0 sits over block 1
    assert learn.support_z(pos, half, 1) == 0.0  # block 1 is on the table; block 0 is above it, not under
    assert learn.support_z(pos, half, 2) == 0.0


def test_rollouts_do_not_cross_segments(logged):
    starts = learn.valid_starts(logged, 25)
    assert len(starts) > 50 and np.all(logged["seg"][starts] == logged["seg"][starts + 25])


def test_classical_rule_is_exact_when_its_assumptions_hold(kin):
    """Synthetic log: the arm reaches every command, and a gripped block moves rigidly with the hand."""
    n = 30
    Q = HOME_Q + np.linspace(0, 0.3, n)[:, None] * np.array([1, 0.5, -0.4, 0.3, 0.2, -0.3, 0.6])
    fk = [kin.fk(q) for q in Q]
    ee, Ree = np.array([f[0] for f in fk]), np.array([f[1] for f in fk])
    rel = np.array([0.002, -0.001, 0.004])
    D = {"seg": np.ones(n, int), "phase": np.full(n, 4), "q": Q, "dq": np.zeros((n, 7)), "w": np.zeros((n, 2)),
         "p": ee + Ree @ rel, "R": Ree.copy(), "v": np.zeros((n, 6)), "ee": ee, "Ree": Ree, "half": np.full(n, 0.02),
         "sup": np.zeros(n), "act": np.column_stack([np.vstack([Q[1:], Q[-1:]]), np.zeros(n)]), "grip": np.ones(n, bool)}
    starts = np.array([0, 5, 10])
    for errs in learn.rollout_errors(D, starts, 10, kin, rule="classical"):
        assert np.all(errs < 1e-6)
    block_mm, rot_deg, ee_mm = learn.rollout_errors(D, starts, 10, kin, rule="persist")
    assert np.all(block_mm > 5) and np.all(ee_mm > 5) and np.all(rot_deg > 1)
    D["grip"][:] = False  # not gripped: the rule leaves the block where it was, like persistence
    assert np.allclose(learn.rollout_errors(D, starts, 10, kin, rule="classical")[0], block_mm)


def test_model_fits_a_known_linear_map():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4000, 5))
    Y = X @ rng.normal(size=(5, 3))
    model = learn.Model(seed=0, hidden=64)
    model.fit(X[:3500], Y[:3500], X[3500:], Y[3500:], epochs=200)  # 4 batches an epoch
    assert np.abs(model(X[3500:]) - Y[3500:]).mean() < 0.05 * np.abs(Y).mean()
