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
SPLITS = {"train": (20000, 3000), "val": (30000, 500), "test": (40000, 1000),  # first episode seed, pushes
          # the multi-push study (docs/PLAN_push_multi.md): slower pushes too, and two shifted table frictions
          "fine_train": (60000, 3000), "fine_val": (70000, 500), "fine_test": (80000, 1000),
          "fine_low": (82000, 1000), "fine_high": (84000, 1000)}
SHIFT = {"fine_low": 0.25, "fine_high": 0.6}  # table friction of the shifted test splits
SIZES = (100, 300, 1000, 3000)


def _rot(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _sample(seed):
    """The block's start (xy, yaw) and the push of an episode: (face 0-3, offset along the face in half-widths,
    direction off the face normal in rad, speed in m/s)."""
    rng = np.random.default_rng([seed, 2])
    p0, yaw = np.array([rng.uniform(0.42, 0.58), rng.uniform(-0.12, 0.12)]), rng.uniform(0, 2 * np.pi)
    return p0, yaw, _random_push(rng)


def _random_push(rng, slow=0.04):
    return (int(rng.integers(4)), rng.uniform(-0.8, 0.8), rng.uniform(-np.pi / 6, np.pi / 6), rng.uniform(slow, 0.12))


def _command(h, p0, yaw, push, dt=0.02):
    """Where the rod starts, 5 mm clear of the face, and how far its command moves per control step."""
    face, off, ang, speed = push
    out = _rot(yaw + face * np.pi / 2) @ np.array([1.0, 0])  # outward normal of the pushed face
    return p0 + out * (h + ROD_RADIUS + 0.005) + _rot(np.pi / 2) @ out * off * h, _rot(ang) @ -out * speed * dt


def _pose(env):
    d, a = env.data, env.scene.block_q[0]
    return np.array([*d.qpos[a:a + 2], 2 * np.arctan2(d.qpos[a + 6], d.qpos[a + 3])])


def push_once(env, push, at=None):
    """One push on the block where it lies (the command is laid out from the pose `at` if given). The arm is placed
    at the start, not driven there. Returns the block's pose before and after and the rod's measured path
    (41 x 2), or None if the arm cannot reach."""
    s, d = env.scene, env.data
    at = _pose(env) if at is None else at
    start, step = _command(s.block_half[0], at[:2], at[2], push, env.dt)
    z = ROD_TIP + 0.003
    q = env.kin.ik(np.array([*start, z]), np.pi / 2, HOME_Q)
    if q is None:
        return None
    d.qpos[s.arm_q] = d.ctrl[:7] = q
    d.qvel[s.arm_v] = 0
    mujoco.mj_forward(env.model, d)
    for _ in range(10):
        env.step(np.array([*q, 1.0]))
    before, rod = _pose(env), [d.site_xpos[s.site][:2].copy()]
    for k in range(1, 41):  # 0.5 s of pushing, then 0.3 s for the arm to catch up and the block to stop
        if k <= 25:
            q = env.kin.ik(np.array([*(start + step * k), z]), np.pi / 2, q)
            if q is None:
                return None
        env.step(np.array([*q, 1.0]))
        rod.append(d.site_xpos[s.site][:2].copy())
    return before, _pose(env), np.array(rod)


def _env(seed, mu):
    env = StackEnv(SceneConfig(seed=seed, n_blocks=1, obstacles=(), rod=True))
    env.model.geom_friction[env.model.geom("block0").id, 0] = mu
    return env


def _place(env, pose):
    a = env.scene.block_q[0]
    env.data.qpos[a:a + 7] = [pose[0], pose[1], env.scene.block_half[0], np.cos(pose[2] / 2), 0, 0, np.sin(pose[2] / 2)]


def episode(seed, nudge=0.0, push=None, mu=TABLE_MU):
    """One push: the episode's own, or `push` on the same block. Returns half-width, face offset (half-widths),
    direction off the face normal (rad), the block's start (x, y, yaw), its end (x, y, yaw) and the rod's measured
    path (41 x 2)."""
    env = _env(seed, mu)
    p0, yaw, own = _sample(seed)
    _, off, ang, _ = push = own if push is None else push
    _place(env, [p0[0] + nudge, p0[1], yaw])
    before, after, rod = push_once(env, push, at=[*p0, yaw])
    assert env.collision_steps == 0, f"seed {seed}: the rod touched the table"
    return np.array([env.scene.block_half[0], off, ang, *before, *after, *np.ravel(rod)])


def _fine(seed, mu):
    return episode(seed, push=_random_push(np.random.default_rng([seed, 4]), FINE), mu=mu)


def load(split):
    """The pushes of a split as an (n, 91) array, collected once and cached under data/."""
    path = DATA / f"push_{split}.npy"
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        first, n = SPLITS[split]
        seeds = range(first, first + n)
        with Pool() as pool:
            rows = (pool.starmap(_fine, [(k, SHIFT.get(split, TABLE_MU)) for k in seeds], chunksize=20)
                    if split.startswith("fine") else pool.map(episode, seeds, chunksize=20))
        np.save(path, np.array(rows))
    return np.load(path)


def analytical(h, pose, rod, mu=ROD_MU, sub=20, table=TABLE_MU):
    """Quasi-static push model of Kloss et al. (arXiv 1710.04102, eqs 1-10), integrated along the rod's path.

    l, the ratio of the block's largest friction torque to its largest friction force, is taken from this
    simulator's contact model: a box rests on its four corners, each with torsional friction. Nothing is fitted.
    """
    l2 = 2 * h * h + (TORSION / table) ** 2  # sliding and torsional friction combine as an ellipse at each corner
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


def arrays(D, table=TABLE_MU, sub=20):
    """Inputs, targets and the analytical prediction of the targets, all in the block's starting frame.

    Inputs: half-width, the rod's start and its net displacement. Targets: block displacement (m) and turn (rad).
    `table` is the table friction the analytical model assumes; None skips that model (zeros).
    """
    X, Y, A = [], [], []
    for row in D:
        h, before, after, rod = row[0], row[3:6], row[6:9], row[9:].reshape(-1, 2)
        R = _rot(before[2]).T
        frame = lambda end: np.array([*R @ (end[:2] - before[:2]), _wrap(end[2] - before[2])])
        X.append([h, *R @ (rod[0] - before[:2]), *R @ (rod[-1] - rod[0])])
        Y.append(frame(after))
        A.append(frame(analytical(h, before, rod, sub=sub, table=table)) if table else np.zeros(3))
    return np.array(X), np.array(Y), np.array(A)


def errors(pred, Y):
    """Mean translation error (mm) and mean absolute rotation error (deg)."""
    return (float(1000 * np.linalg.norm(pred[:, :2] - Y[:, :2], axis=1).mean()),
            float(np.degrees(np.abs(_wrap(pred[:, 2] - Y[:, 2]))).mean()))


def fit(Xt, Yt, At, Xv, Yv, Av, seed, residual):
    """Trains on (Xt, Yt), keeps the weights best on the validation pushes. Returns predict(X, A)."""
    if residual:
        Xt, Yt, Xv, Yv = np.c_[Xt, At], Yt - At, np.c_[Xv, Av], Yv - Av
    model = Model(seed, hidden=128)
    model.fit(Xt, Yt, Xv, Yv, epochs=int(np.ceil(3000 / np.ceil(len(Xt) / 1024))))  # about 3,000 gradient steps
    return Fit(model, residual)


class Fit:
    """A trained push model as predict(X, A). A class, not a closure, so it can be sent to worker processes."""

    def __init__(self, model, residual):
        self.model, self.residual = model, residual

    def __call__(self, X, A):
        return self.model(np.c_[X, A]) + A if self.residual else self.model(X)


def physics_only(X, A):
    return A


def _lagged(h, pose, push):
    """The rod's path for a push not yet made: its command, followed with the servo's 0.1 s lag."""
    start, step = _command(h, pose[:2], pose[2], push)
    r, rod = start, [start]
    for k in range(1, 41):
        cmd = start + step * min(k, 25)
        r = cmd - (cmd - r) * np.exp(-0.02 / 0.1)
        rod.append(r)
    return rod


def candidates(seed, n=300):
    """A planning trial: the episode's own push (first) and n random ones on the same block, with each model's
    inputs. The target is where the episode's own push really left the block.

    Returns (pushes, inputs, target in the block's starting frame, analytical predictions, start, end).
    """
    row = episode(seed)
    h, before = row[0], row[3:6]
    rng = np.random.default_rng([seed, 3])
    rows = []
    pushes = [_sample(seed)[2]] + [_random_push(rng) for _ in range(n)]
    for push in pushes:
        rows.append([*row[:9], *np.ravel(_lagged(h, before, push))])
    X, Y, A = arrays(np.array(rows))
    return pushes, X, Y[0], A, before, row[6:9]


def plan():
    """Stage 2: each model chooses one push to bring the block to a target pose; the push is run and scored."""
    (Xt, Yt, At), (Xv, Yv, Av) = (arrays(load(k)) for k in ("train", "val"))
    models = {"analytical": physics_only, "network": fit(Xt, Yt, At, Xv, Yv, Av, 0, False),
              "residual": fit(Xt, Yt, At, Xv, Yv, Av, 0, True)}
    seeds = range(50000, 50200)
    with Pool() as pool:
        trials = pool.map(candidates, seeds, chunksize=5)
        gap = lambda end, target: (1000 * np.linalg.norm(end[:2] - target[:2]), np.degrees(abs(_wrap(end[2] - target[2]))))
        res = {"nothing": np.mean([gap(before, target) for *_, before, target in trials], axis=0).tolist()}
        for name, model in models.items():
            picks = []
            for pushes, X, y, A, _, _ in trials:
                pred = model(X, A)
                cost = np.linalg.norm(pred[:, :2] - y[:2], axis=1) + 0.03 * np.abs(_wrap(pred[:, 2] - y[2]))
                picks.append(int(np.argmin(cost)))
            ends = pool.starmap(episode, [(seed, 0.0, t[0][k]) for seed, t, k in zip(seeds, trials, picks)], chunksize=5)
            errs = np.array([gap(end[6:9], t[5]) for end, t in zip(ends, trials)])
            res[name] = {"mm": float(errs[:, 0].mean()), "deg": float(errs[:, 1].mean()),
                         "mm_median": float(np.median(errs[:, 0])), "mm_p90": float(np.percentile(errs[:, 0], 90)),
                         "deg_p90": float(np.percentile(errs[:, 1], 90)), "chose_target_push": float(np.mean(np.array(picks) == 0))}
            print(name, res[name], flush=True)
    print("nothing", res["nothing"])
    (DATA / "push_plan_results.json").write_text(json.dumps(res, indent=1))


TURN = 0.1  # metres of distance that a radian of turn error costs when choosing a push
TOL = (0.001, np.radians(1))  # distance and turn within which a multi-push trial counts as at the target
FINE = 0.012  # m/s: the slowest push of the multi-push study, a block travel of about 1 mm
BOX = np.array([[0.44, 0.56], [-0.10, 0.10]])  # where block starts and targets are drawn (x, y)


def gap(pose, target):
    """Distance (m) and turn (rad) between two block poses. A cube looks the same every quarter turn."""
    return np.linalg.norm(pose[:2] - target[:2]), abs((pose[2] - target[2] + np.pi / 4) % (np.pi / 2) - np.pi / 4)


def cost(pose, target):
    d, turn = gap(pose, target)
    return d + TURN * turn


def trial(seed):
    """Block start and target pose of a multi-push trial: 6 to 15 cm apart, any yaw, drawn independently."""
    rng = np.random.default_rng([seed, 5])
    draw = lambda: np.array([*rng.uniform(BOX[:, 0], BOX[:, 1]), rng.uniform(0, 2 * np.pi)])
    while True:
        start, target = draw(), draw()
        if 0.06 <= np.linalg.norm(start[:2] - target[:2]) <= 0.15:
            return start, target


def guesses(h, pose, pushes, predict, table):
    """Where `predict` says each push would leave a block now at `pose` (n x 3, world frame)."""
    rows = [[h, 0, 0, *pose, *pose, *np.ravel(_lagged(h, pose, push))] for push in pushes]
    X, _, A = arrays(np.array(rows), table, sub=5)  # coarser integration than the study's 20: 3 micrometres apart
    out = predict(X, A)
    return np.c_[pose[:2] + out[:, :2] @ _rot(pose[2]).T, pose[2] + out[:, 2]]


def chase(seed, predict, mu=TABLE_MU, table=TABLE_MU, blind=False, n=300, budget=15, tol=TOL, guess=guesses):
    """Pushes a block toward a target pose, each push the best of n random ones by the cost `predict` expects.

    Replanning (default): after every push the block's pose is measured and the next push planned from it.
    Blind: the planner never looks; it plans every push from where its own predictions say the block is.
    `mu` is the table friction of the scene, `table` the one the analytical model assumes (None: model not used).
    Returns why it stopped (within `tol` as far as the planner knows: stopped; no push expected to help: stalled;
    arm cannot reach: unreachable; rod would start inside the block: collided; or budget) and the true distance
    (mm) and turn (deg) to the target at the start and after each push.
    """
    env = _env(seed, mu)
    h, (pose, target) = env.scene.block_half[0], trial(seed)
    _place(env, pose)
    mujoco.mj_forward(env.model, env.data)
    left = lambda: [1000 * gap(_pose(env), target)[0], float(np.degrees(gap(_pose(env), target)[1]))]
    trace, end = [left()], "budget"
    for k in range(budget):
        if all(np.array(gap(pose, target)) <= tol):
            end = "stopped"
            break
        pushes = [_random_push(np.random.default_rng([seed, 6, k, j]), FINE) for j in range(n)]
        ends = guess(h, pose, pushes, predict, table)
        costs = [cost(g, target) for g in ends]
        best = int(np.argmin(costs))
        if costs[best] >= cost(pose, target):
            end = "stalled"
            break
        true = _pose(env)
        loc = _rot(true[2]).T @ (_command(h, pose[:2], pose[2], pushes[best])[0] - true[:2])
        if np.linalg.norm(loc - np.clip(loc, -h, h)) < ROD_RADIUS:
            end = "collided"
            break
        if push_once(env, pushes[best], at=pose) is None:
            end = "unreachable"
            break
        for _ in range(50):  # a second for the block to come to rest before its pose is read
            env.step(np.array([*env.data.ctrl[:7], 1.0]))
        pose = ends[best] if blind else _pose(env)
        trace.append(left())
    return {"end": end, "pushes": len(trace) - 1, "trace": trace}


def multi():
    """Several pushes to a target pose, replanning or blind, at the training friction and two shifted ones."""
    (Xt, Yt, At), (Xv, Yv, Av) = arrays(load("fine_train")), arrays(load("fine_val"))
    learned = {name: [fit(Xt, Yt, At, Xv, Yv, Av, seed, name == "residual") for seed in range(3)]
               for name in ("network", "residual")}
    out_file = DATA / "push_multi_results.json"
    seeds, res = range(90000, 90200), json.loads(out_file.read_text()) if out_file.exists() else {}  # resumes
    mean = lambda rows: np.mean(rows, axis=0).tolist()
    with Pool() as pool:
        for split, mu in (("fine_test", TABLE_MU), *SHIFT.items()):
            X, Y, A = arrays(load(split))
            one = {"zero": errors(np.zeros_like(Y), Y), "analytical": errors(A, Y)}
            models = {"analytical": [(physics_only, TABLE_MU)]}
            if mu != TABLE_MU:
                one["analytical told"] = errors(arrays(load(split), mu)[2], Y)
                models["analytical told"] = [(physics_only, mu)]
            for name, fits in learned.items():
                one[name] = mean([errors(f(X, A), Y) for f in fits])
                models[name] = [(f, TABLE_MU if name == "residual" else None) for f in fits]
            res[f"{mu}/one push"] = one
            print(mu, "one push", {k: np.round(v, 2).tolist() for k, v in one.items()}, flush=True)
            for blind in (False, True):
                for name, variants in models.items():
                    key = f"{mu}/{'blind' if blind else 'replan'}/{name}"
                    if key in res:
                        continue
                    runs = [pool.starmap(chase, [(k, f, mu, table, blind) for k in seeds], chunksize=2)
                            for f, table in variants]
                    fin = np.array([[r["trace"][-1] for r in run] for run in runs])  # variants x trials x (mm, deg)
                    ends = [[r["end"] for r in run] for run in runs]
                    share = lambda ok: float(np.mean([[ok(e) for e in run] for run in ends]))
                    out = {"stopped": share(lambda e: e == "stopped"), "no collision": share(lambda e: e != "collided"),
                           "within tolerance": float(np.mean((fin[..., 0] <= 1000 * TOL[0]) & (fin[..., 1] <= np.degrees(TOL[1])))),
                           "pushes": float(np.mean([[r["pushes"] for r in run] for run in runs])),
                           "mm": float(fin[..., 0].mean()), "deg": float(fin[..., 1].mean()),
                           "mm median": mean(np.median(fin[..., 0], axis=1)), "deg median": mean(np.median(fin[..., 1], axis=1)),
                           "runs": [[(r["end"], r["pushes"], *r["trace"][-1]) for r in run] for run in runs]}
                    res[key] = out
                    out_file.write_text(json.dumps(res, indent=1))
                    print(mu, "blind" if blind else "replan", name, {k: np.round(v, 2) for k, v in out.items() if k != "runs"}, flush=True)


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
            runs = [errors(fit(Xt[:n], Yt[:n], At[:n], Xv, Yv, Av, seed, residual)(X, A), Y) for seed in range(3)]
            res[f"{name}/{n}"] = [float(np.mean(r)) for r in zip(*runs)] + [runs]
            print(name, n, np.round(res[f"{name}/{n}"][:2], 3), flush=True)
        runs = [errors(fit(Xt[keep], Yt[keep], At[keep], Xv, Yv, Av, seed, residual)(X[held], A[held]), Y[held])
                for seed in range(3)]
        res[f"held/{name}"] = [float(np.mean(r)) for r in zip(*runs)] + [runs]
    out.write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(k, np.round(v[:2], 3) if isinstance(v, (list, tuple)) else v)


if __name__ == "__main__":
    {"plan": plan, "multi": multi}.get("".join(sys.argv[1:]), main)()
