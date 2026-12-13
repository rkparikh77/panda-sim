"""Learned dynamics on stacking rollouts, and its open-loop error by task phase (docs/PLAN_contact_phase_error.md)."""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

from .baseline import BaselineStacker
from .env import StackEnv
from .kin import Kin
from .scene import SceneConfig

PHASES = ["transit", "approach", "grasp", "lift", "carry", "lower", "release", "retreat"]
DATA = Path(__file__).resolve().parent.parent / "data"
SPLITS = {"train": (range(0, 140), False), "val": (range(140, 160), False), "test": (range(160, 200), False),
          "shift": (range(160, 200), True)}


def _mat(quat):
    out = np.zeros(9)
    mujoco.mju_quat2Mat(out, quat)
    return out.reshape(3, 3)


def _rotvec(R):
    """Rotation vector of a rotation matrix."""
    quat, out = np.zeros(4), np.zeros(3)
    mujoco.mju_mat2Quat(quat, R.flatten())
    mujoco.mju_quat2Vel(out, quat, 1.0)
    return out


def _expm(w):
    """Rotation matrix of a rotation vector."""
    quat, out = np.zeros(4), np.zeros(9)
    mujoco.mju_axisAngle2Quat(quat, w / (np.linalg.norm(w) + 1e-12), np.linalg.norm(w))
    mujoco.mju_quat2Mat(out, quat)
    return out.reshape(3, 3)


def support_z(pos, half, i):
    """Height of whatever is under block i: the top of another block it overlaps in plan view, else the table (0)."""
    tops = [pos[j, 2] + half[j] for j in range(len(half))
            if j != i and np.all(np.abs(pos[j, :2] - pos[i, :2]) < half[i] + half[j]) and pos[j, 2] < pos[i, 2]]
    return max(tops, default=0.0)


def collect(seeds, randomize):
    """Runs the baseline and logs one row per control step for the block being handled."""
    rows = {k: [] for k in ("seg", "phase", "q", "dq", "w", "p", "R", "v", "ee", "Ree", "half", "sup", "act", "grip")}
    seg = 0
    for seed in seeds:
        env, policy = StackEnv(SceneConfig(seed=seed, randomize=randomize)), BaselineStacker()
        obs, s, d = env.reset(), env.scene, env.data
        policy.reset(env)
        last = None
        while (action := policy(obs)) is not None:
            i = policy.active
            if i != last:
                seg, last = seg + 1, i
            a, b = s.block_q[i], s.block_v[i]
            finger = any({s.kind[c.geom1], s.kind[c.geom2]} == {1, 2} and i in (s.geom_block[c.geom1], s.geom_block[c.geom2])
                         for c in d.contact[:d.ncon])
            rows["seg"].append(seg)
            rows["phase"].append(PHASES.index(policy.phase))
            rows["q"].append(obs["q"])
            rows["dq"].append(obs["dq"])
            rows["w"].append([d.qpos[s.finger_q].sum(), d.qvel[s.finger_q].sum()])  # arm and finger joints: same index in qvel
            rows["p"].append(d.qpos[a:a + 3].copy())
            rows["R"].append(_mat(d.qpos[a + 3:a + 7]))
            rows["v"].append(d.qvel[b:b + 6].copy())
            rows["ee"].append(obs["ee_pos"])
            rows["Ree"].append(_mat(obs["ee_quat"]))
            rows["half"].append(s.block_half[i])
            rows["sup"].append(support_z(obs["block_pos"], s.block_half, i))
            rows["act"].append(np.asarray(action, float))
            rows["grip"].append(finger)
            obs = env.step(action)
    return {k: np.array(v) for k, v in rows.items()}


def load(split):
    """The logged rollouts of a split, collected once and cached under data/."""
    path = DATA / f"{split}.npz"
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        np.savez_compressed(path, **collect(*SPLITS[split]))
    return dict(np.load(path))


def features(q, dq, w, p, R, v, ee, half, sup, act):
    """Model input, for arrays with a leading batch axis."""
    return np.concatenate([q, dq, w, p - ee, p[:, 2:3], R[:, :, :2].reshape(len(q), 6), v, half[:, None],
                           (p[:, 2] - half - sup)[:, None], act[:, :7] - q, act[:, 7:]], axis=1)


def targets(D):
    """One-step changes in state, for every row whose successor is in the same segment. Returns (rows, targets)."""
    idx = np.flatnonzero(D["seg"][1:] == D["seg"][:-1])
    rot = np.array([_rotvec(D["R"][k + 1] @ D["R"][k].T) for k in idx])
    return idx, np.concatenate([D[k][idx + 1] - D[k][idx] for k in ("q", "dq", "w", "p")] + [rot, D["v"][idx + 1] - D["v"][idx]],
                               axis=1)


def _features_of(D, idx):
    return features(*(D[k][idx] for k in ("q", "dq", "w", "p", "R", "v", "ee", "half", "sup", "act")))


class Model:
    """An MLP on normalised inputs and targets, predicting the one-step change in state."""

    def __init__(self, seed=0, hidden=256):
        torch.manual_seed(seed)
        self.net, self.hidden = None, hidden

    def fit(self, X, Y, Xv, Yv, epochs=40):
        self.mx, self.sx, self.my, self.sy = X.mean(0), X.std(0) + 1e-6, Y.mean(0), Y.std(0) + 1e-6
        h = self.hidden
        self.net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], h), torch.nn.SiLU(), torch.nn.Linear(h, h), torch.nn.SiLU(),
                                       torch.nn.Linear(h, h), torch.nn.SiLU(), torch.nn.Linear(h, Y.shape[1]))
        t = lambda a, m, s: torch.tensor((a - m) / s, dtype=torch.float32)
        X, Y, Xv, Yv = t(X, self.mx, self.sx), t(Y, self.my, self.sy), t(Xv, self.mx, self.sx), t(Yv, self.my, self.sy)
        opt = torch.optim.Adam(self.net.parameters(), 1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        best, state = np.inf, None
        for _ in range(epochs):
            for batch in torch.randperm(len(X)).split(1024):
                opt.zero_grad()
                torch.nn.functional.mse_loss(self.net(X[batch]), Y[batch]).backward()
                opt.step()
            sched.step()
            with torch.no_grad():
                val = torch.nn.functional.mse_loss(self.net(Xv), Yv).item()
            if val < best:  # keep the weights that did best on the validation scenes
                best, state = val, {k: v.clone() for k, v in self.net.state_dict().items()}
        self.net.load_state_dict(state)
        return best

    def __call__(self, X):
        with torch.no_grad():
            return self.net(torch.tensor((X - self.mx) / self.sx, dtype=torch.float32)).numpy() * self.sy + self.my


def rollout_errors(D, starts, H, kin, model=None, rule=None):
    """Open-loop H-step errors from each start row: block position (mm), block rotation (deg), grasp point (mm).

    model: a learned Model. rule: "persist", "classical" (the arm follows its command exactly; a gripped block moves
    rigidly with the hand, an ungripped one stays still) or "lag" (the same, but the arm closes on its command as a
    first-order lag with the servo's own time constant, damping gain / stiffness gain = 0.1 s; nothing is fitted).
    """
    def fk(Q):
        out = [kin.fk(q) for q in Q]
        return np.array([o[0] for o in out]), np.array([o[1] for o in out])

    q, dq, w, p, R, v = (D[k][starts].copy() for k in ("q", "dq", "w", "p", "R", "v"))
    ee, Ree = D["ee"][starts], D["Ree"][starts]
    half, sup = D["half"][starts], D["sup"][starts]
    if rule in ("classical", "lag"):
        rel_p = np.einsum("nji,nj->ni", Ree, p - ee)  # block in the hand frame at the start
        rel_R = np.einsum("nji,njk->nik", Ree, R)
    for h in range(H):
        act = D["act"][starts + h]
        if model is not None:
            d = model(features(q, dq, w, p, R, v, ee, half, sup, act))
            q, dq, w, p, v = q + d[:, :7], dq + d[:, 7:14], w + d[:, 14:16], p + d[:, 16:19], v + d[:, 22:28]
            R = np.array([_expm(r) @ Rk for r, Rk in zip(d[:, 19:22], R)])
            ee, Ree = fk(q)
        elif rule in ("classical", "lag"):
            q = act[:, :7] if rule == "classical" else act[:, :7] - (act[:, :7] - q) * np.exp(-0.02 / 0.1)
            ee, Ree = fk(q)
            held = D["grip"][starts] & (act[:, 7] < 0.5)
            p = np.where(held[:, None], ee + np.einsum("nij,nj->ni", Ree, rel_p), p)
            R = np.where(held[:, None, None], np.einsum("nij,njk->nik", Ree, rel_R), R)
    if model is None:
        ee = fk(q)[0]
    end = starts + H
    rot = np.array([np.degrees(np.linalg.norm(_rotvec(a @ b.T))) for a, b in zip(R, D["R"][end])])
    return (1000 * np.linalg.norm(p - D["p"][end], axis=1), rot, 1000 * np.linalg.norm(ee - D["ee"][end], axis=1))


def valid_starts(D, H, every=5):
    """Rows from which H more steps stay inside the same segment, thinned to every fifth."""
    n = len(D["seg"])
    idx = np.arange(0, n - H, every)
    return idx[D["seg"][idx] == D["seg"][idx + H]]


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA / "results.json"
    train, val = load("train"), load("val")
    (it, Yt), (iv, Yv) = targets(train), targets(val)
    Xt, Xv = _features_of(train, it), _features_of(val, iv)
    print(f"train rows {len(it)}  val rows {len(iv)}  per phase {np.bincount(train['phase'][it], minlength=8).tolist()}")
    models = []
    for seed in range(3):
        models.append(Model(seed))
        print(f"model {seed}: best validation loss {models[-1].fit(Xt, Yt, Xv, Yv):.4f}")
    kin = Kin(StackEnv(SceneConfig(seed=0)).scene)  # only its arm kinematics are used, which do not depend on the scene
    results = {}
    for split in ("test", "shift"):
        D = load(split)
        for H in (10, 25):
            starts = valid_starts(D, H)
            methods = {f"model{k}": rollout_errors(D, starts, H, kin, model=m) for k, m in enumerate(models)}
            methods["persist"] = rollout_errors(D, starts, H, kin, rule="persist")
            methods["classical"] = rollout_errors(D, starts, H, kin, rule="classical")
            methods["lag"] = rollout_errors(D, starts, H, kin, rule="lag")
            for name, errs in methods.items():
                for ph, phase in enumerate(PHASES):
                    sel = D["phase"][starts] == ph
                    results[f"{split}/H{H}/{name}/{phase}"] = {
                        "n": int(sel.sum()), **{f"{m}_{s}": float(np.percentile(e[sel], q))
                                                for m, e in zip(("block_mm", "rot_deg", "ee_mm"), errs)
                                                for s, q in (("median", 50), ("p90", 90))}}
    out.write_text(json.dumps(results, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
