"""Planar pushing with a rod: analytical, learned and residual models of one push (docs/PLAN_push_models.md)."""
import json
import sys
from multiprocessing import Pool

import mujoco
import numpy as np

from .env import StackEnv
from .learn import DATA, Model
from .scene import HOME_Q, ROD_RADIUS, ROD_TIP, SceneConfig

TABLE_MU, ROD_MU, TORSION = 0.4, 0.3, 0.02  # block on table; rod on block; the block's torsional coefficient (m)
SPLITS = {"train": (20000, 3000), "val": (30000, 500), "test": (40000, 1000)}  # first episode seed, pushes
SIZES = (100, 300, 1000, 3000)


def _rot(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def episode(seed, nudge=0.0):
    """One push. Returns half-width, face offset (half-widths), direction off the face normal (rad), the block's
    start (x, y, yaw), its end (x, y, yaw) and the rod's measured path (41 x 2)."""
    env = StackEnv(SceneConfig(seed=seed, n_blocks=1, obstacles=(), rod=True))
    s, d, m = env.scene, env.data, env.model
    rng = np.random.default_rng([seed, 2])
    h = s.block_half[0]
    p0, yaw = np.array([rng.uniform(0.42, 0.58), rng.uniform(-0.12, 0.12)]), rng.uniform(0, 2 * np.pi)
    out = _rot(yaw + rng.integers(4) * np.pi / 2) @ np.array([1.0, 0])  # outward normal of the pushed face
    off, ang, speed = rng.uniform(-0.8, 0.8), rng.uniform(-np.pi / 6, np.pi / 6), rng.uniform(0.04, 0.12)
    start = p0 + out * (h + ROD_RADIUS + 0.005) + _rot(np.pi / 2) @ out * off * h
    step = _rot(ang) @ -out * speed * env.dt
    m.geom_friction[m.geom("block0").id, 0] = TABLE_MU
    a, z = s.block_q[0], ROD_TIP + 0.003
    d.qpos[a:a + 7] = [p0[0] + nudge, p0[1], h, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    q = env.kin.ik(np.array([*start, z]), np.pi / 2, HOME_Q)
    d.qpos[s.arm_q] = d.ctrl[:7] = q
    mujoco.mj_forward(m, d)
    pose = lambda: np.array([*d.qpos[a:a + 2], 2 * np.arctan2(d.qpos[a + 6], d.qpos[a + 3])])
    for _ in range(10):
        env.step(np.array([*q, 1.0]))
    before, rod = pose(), [d.site_xpos[s.site][:2].copy()]
    for k in range(1, 41):  # 0.5 s of pushing, then 0.3 s for the arm to catch up and the block to stop
        if k <= 25:
            q = env.kin.ik(np.array([*(start + step * k), z]), np.pi / 2, q)
        env.step(np.array([*q, 1.0]))
        rod.append(d.site_xpos[s.site][:2].copy())
    assert env.collision_steps == 0, f"seed {seed}: the rod touched the table"
    return np.array([h, off, ang, *before, *pose(), *np.ravel(rod)])


def load(split):
    """The pushes of a split as an (n, 91) array, collected once and cached under data/."""
    path = DATA / f"push_{split}.npy"
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        first, n = SPLITS[split]
        with Pool() as pool:
            np.save(path, np.array(pool.map(episode, range(first, first + n), chunksize=20)))
    return np.load(path)


def analytical(h, pose, rod, mu=ROD_MU, sub=20):
    """Quasi-static push model of Kloss et al. (arXiv 1710.04102, eqs 1-10), integrated along the rod's path.

    l, the ratio of the block's largest friction torque to its largest friction force, is taken from this
    simulator's contact model: a box rests on its four corners, each with torsional friction. Nothing is fitted.
    """
    l2 = (np.sqrt(2) * h + TORSION / TABLE_MU) ** 2
    p, yaw = np.array(pose[:2], float), float(pose[2])
    for a, b in zip(rod[:-1], rod[1:]):
        u = (b - a) / sub
        for k in range(1, sub + 1):
            R = _rot(yaw)
            loc = R.T @ (a + u * k - p)  # rod centre after this substep, in the block frame
            near = np.clip(loc, -h, h)
            gap = np.linalg.norm(loc - near)
            n = R @ (near - loc) / max(gap, 1e-12)  # from the rod into the block
            if not 1e-9 < gap < ROD_RADIUS or u @ n <= 0:
                continue  # not touching, or moving away
            c = R @ near  # contact point from the block centre
            edges = []  # pusher velocities at the two edges of the friction cone
            for side in (-1, 1):
                f = _rot(side * np.arctan(mu)) @ n
                edges.append(l2 * f + _cross(c, f) * np.array([-c[1], c[0]]))
            if _cross(edges[0], u) >= 0 and _cross(u, edges[1]) >= 0:
                vp = u  # inside the motion cone: the contact sticks
            else:
                e = edges[0] if _cross(edges[0], u) < 0 else edges[1]
                vp = (u @ n) / (e @ n) * e  # slides along the face
            vp = vp * min(1.0, (ROD_RADIUS - gap) / (u @ n))  # only as far as the rod has pushed in
            vo = np.array([(l2 + c[0] ** 2) * vp[0] + c[0] * c[1] * vp[1],
                           c[0] * c[1] * vp[0] + (l2 + c[1] ** 2) * vp[1]]) / (l2 + c @ c)
            p, yaw = p + vo, yaw + _cross(c, vo) / l2
    return np.array([*p, yaw])


def arrays(D):
    """Inputs, targets and the analytical prediction of the targets, all in the block's starting frame.

    Inputs: half-width, the rod's start and its net displacement. Targets: block displacement (m) and turn (rad).
    """
    X, Y, A = [], [], []
    for row in D:
        h, before, after, rod = row[0], row[3:6], row[6:9], row[9:].reshape(-1, 2)
        R = _rot(before[2]).T
        frame = lambda end: np.array([*R @ (end[:2] - before[:2]), _wrap(end[2] - before[2])])
        X.append([h, *R @ (rod[0] - before[:2]), *R @ (rod[-1] - rod[0])])
        Y.append(frame(after))
        A.append(frame(analytical(h, before, rod)))
    return np.array(X), np.array(Y), np.array(A)


def errors(pred, Y):
    """Mean translation error (mm) and mean absolute rotation error (deg)."""
    return (float(1000 * np.linalg.norm(pred[:, :2] - Y[:, :2], axis=1).mean()),
            float(np.degrees(np.abs(_wrap(pred[:, 2] - Y[:, 2]))).mean()))


def fit_predict(Xt, Yt, At, Xv, Yv, Av, X, A, seed, residual):
    """Trains on (Xt, Yt), keeps the weights best on the validation pushes, and predicts for X."""
    if residual:
        Xt, Yt, Xv, Yv, X = np.c_[Xt, At], Yt - At, np.c_[Xv, Av], Yv - Av, np.c_[X, A]
    model = Model(seed, hidden=128)
    model.fit(Xt, Yt, Xv, Yv, epochs=int(np.ceil(3000 / np.ceil(len(Xt) / 1024))))  # about 3,000 gradient steps
    return model(X) + (A if residual else 0)


def main():
    out = DATA / "push_results.json"
    (Xt, Yt, At), (Xv, Yv, Av), (X, Y, A) = (arrays(load(k)) for k in ("train", "val", "test"))
    test = load("test")
    inner = lambda D: (np.abs(D[:, 1]) <= 0.4) & (np.abs(D[:, 2]) <= np.radians(15))
    res = {"zero": errors(np.zeros_like(Y), Y), "analytical": errors(A, Y)}
    with Pool() as pool:
        nudged = np.array(pool.starmap(episode, [(SPLITS["test"][0] + k, 1e-4) for k in range(200)], chunksize=20))
    res["floor"] = errors(arrays(nudged)[1], Y[:200])
    held, keep = ~inner(test), np.flatnonzero(inner(load("train")))[:300]
    res["held/n_train"], res["held/n_test"] = int(len(keep)), int(held.sum())
    res["held/zero"], res["held/analytical"] = errors(np.zeros_like(Y[held]), Y[held]), errors(A[held], Y[held])
    for residual in (False, True):
        name = "residual" if residual else "network"
        for n in SIZES:
            runs = [errors(fit_predict(Xt[:n], Yt[:n], At[:n], Xv, Yv, Av, X, A, seed, residual), Y) for seed in range(3)]
            res[f"{name}/{n}"] = [float(np.mean(r)) for r in zip(*runs)] + [runs]
            print(name, n, np.round(res[f"{name}/{n}"][:2], 3), flush=True)
        runs = [errors(fit_predict(Xt[keep], Yt[keep], At[keep], Xv, Yv, Av, X[held], A[held], seed, residual), Y[held])
                for seed in range(3)]
        res[f"held/{name}"] = [float(np.mean(r)) for r in zip(*runs)] + [runs]
    out.write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(k, np.round(v[:2], 3) if isinstance(v, (list, tuple)) else v)


if __name__ == "__main__":
    main()
