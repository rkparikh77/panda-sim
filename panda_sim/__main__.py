"""Command line: view (interactive viewer), eval (headless batch), render (PNG frames)."""
import argparse
import importlib
import struct
import zlib
from pathlib import Path

import mujoco

from .baseline import BaselineStacker
from .env import StackEnv, run_episode
from .scene import SceneConfig


def _write_png(path, rgb):
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))
    chunk = lambda tag, data: struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def _policy(spec):
    if spec == "baseline":
        return BaselineStacker()
    if spec == "none":
        return lambda obs: None
    module, _, attr = spec.partition(":")
    return getattr(importlib.import_module(module), attr)()


def _config(args, seed):
    obstacles = tuple(o for o in args.obstacles.split(",") if o)
    return SceneConfig(seed=seed, n_blocks=args.blocks, obstacles=obstacles, randomize=args.randomize)


def _report(r, policy):
    why = getattr(policy, "failure", None)
    print(f"seed {r['seed']:3d}  success={r['success']}  stacked={r['stacked']}  "
          f"collision_steps={r['collision_steps']}  steps={r['steps']}  limits "
          + " ".join(f"{k}={v:.2f}" for k, v in r["limit_peaks"].items())
          + (f"  touched={r['collided']}" if r["collided"] else "") + (f"  ({why})" if why else ""))


def make_control(env, policy):
    """A MuJoCo control callback that runs `policy` at the env's control rate and scores the episode once."""
    ep = {"t": None, "done": None, "hit": False}  # last control time; time the policy finished; contact since then

    def control(model, data):
        if data is not env.data or ep.get("busy"):
            return
        if ep["t"] is None or data.time < ep["t"]:  # first step, or the simulation was reset from the viewer
            if ep["t"] is not None:
                # the viewer's Reset leaves the arm in its all-zero pose, which is outside the joint limits and
                # self-colliding; go to the home keyframe instead, and recompute so this step sees it
                ep["busy"] = True
                mujoco.mj_resetDataKeyframe(model, data, 0)
                mujoco.mj_forward(model, data)
                ep["busy"] = False
            env.begin()
            if hasattr(policy, "reset"):
                policy.reset(env)
            ep.update(t=data.time - env.dt, done=None)
        ep["hit"] |= env._check_contacts()
        env.track_limits()
        if data.time - ep["t"] < env.dt - 1e-9:
            env.pre_step()
            return
        ep["t"] = data.time
        env.collision_steps += ep["hit"]
        ep["hit"] = False
        if ep["done"] is None:
            action = policy(env.obs())
            if action is None:
                ep["done"] = data.time
                env._ramp[:] = 0  # hold the last command
            else:
                env.apply(action)
        elif ep["done"] >= 0 and data.time > ep["done"] + 1.0:  # settled: score once
            _report(env.result(round(ep["done"] / env.dt)), policy)
            ep["done"] = -1
        env.pre_step()

    return control


def view(args):
    """Opens MuJoCo's own viewer and drives the policy from its physics loop, so pause, reset and dragging all work."""
    import mujoco.viewer
    env = StackEnv(_config(args, args.seed))
    mujoco.set_mjcb_control(make_control(env, _policy(args.policy)))
    mujoco.viewer.launch(env.model, env.data)


def evaluate(args):
    results = []
    for seed in range(args.start, args.start + args.seeds):
        policy = _policy(args.policy)
        results.append(run_episode(StackEnv(_config(args, seed)), policy))
        _report(results[-1], policy)
    n = len(results)
    print(f"\nsuccess {sum(r['success'] for r in results)}/{n}   stacked {sum(r['stacked'] for r in results)}/{n}   "
          f"episodes with a collision {sum(r['collision_steps'] > 0 for r in results)}/{n}   "
          f"collision steps {sum(r['collision_steps'] for r in results)}")
    print("episodes over a joint limit:  " + "   ".join(
        f"{k} {sum(r['limit_peaks'][k] > 1 for r in results)}/{n} (worst {max(r['limit_peaks'][k] for r in results):.2f}x)"
        for k in results[0]["limit_peaks"]))


def render(args):
    env, policy = StackEnv(_config(args, args.seed)), _policy(args.policy)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cam, count = mujoco.MjvCamera(), [0]
    mujoco.mjv_defaultFreeCamera(env.model, cam)
    with mujoco.Renderer(env.model, 480, 640) as renderer:
        def snap(e):
            if count[0] % args.every == 0:
                renderer.update_scene(e.data, cam)
                _write_png(out / f"frame_{count[0]:05d}.png", renderer.render())
            count[0] += 1

        _report(run_episode(env, policy, on_step=snap), policy)
        renderer.update_scene(env.data, cam)
        _write_png(out / "final.png", renderer.render())
    print(f"frames in {out}")


def main():
    p = argparse.ArgumentParser(prog="panda_sim", description="Franka Panda block stacking in MuJoCo (simulation).")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("view", view), ("eval", evaluate), ("render", render)):
        c = sub.add_parser(name)
        c.set_defaults(fn=fn)
        c.add_argument("--blocks", type=int, default=3)
        c.add_argument("--obstacles", default="box,wall,shelf", help="comma list of box, wall, shelf; '' for none")
        c.add_argument("--policy", default="baseline", help="baseline, none, or module:Class of your own policy")
        c.add_argument("--randomize", action="store_true", help="randomise block mass/friction, grip and damping")
        if name == "eval":
            c.add_argument("--seeds", type=int, default=20)
            c.add_argument("--start", type=int, default=0)
        else:
            c.add_argument("--seed", type=int, default=0)
        if name == "render":
            c.add_argument("--out", default="frames")
            c.add_argument("--every", type=int, default=100)
    args = p.parse_args()
    if args.blocks < 1:
        p.error("--blocks must be at least 1")
    args.fn(args)


if __name__ == "__main__":
    main()
