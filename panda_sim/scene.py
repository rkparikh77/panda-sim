"""Seeded scene generation: Panda on a table, coloured blocks, a goal marker and obstacles."""
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

PANDA_XML = Path(__file__).resolve().parent.parent / "third_party/franka_emika_panda/panda.xml"
ROD_RADIUS, ROD_TIP = 0.006, 0.092  # metres
HOME_Q = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853])
BOX = mujoco.mjtGeom.mjGEOM_BOX
COLORS = [(0.9, 0.2, 0.2), (0.2, 0.5, 0.9), (0.2, 0.75, 0.3), (0.95, 0.75, 0.1), (0.6, 0.3, 0.8), (0.95, 0.5, 0.1)]
X_RANGE, Y_RANGE, MAX_REACH = (0.32, 0.65), (-0.32, 0.32), 0.66  # where blocks and the goal may go
OBSTACLE_CLEARANCE = 0.13  # obstacle edge to block/goal centre: room for the open hand
BLOCK_SPACING, GOAL_SPACING = 0.10, 0.14


@dataclass
class SceneConfig:
    seed: int = 0
    n_blocks: int = 3
    block_half: tuple = (0.02, 0.028)  # cube half-size range in metres; the gripper opens to 0.08
    obstacles: tuple = ("box", "wall", "shelf")  # any subset; () for an empty table
    randomize: bool = False  # draw block mass and friction, gripper stiffness and joint damping from the seed
    rod: bool = False  # a round pusher fixed to the hand, its tip ROD_TIP below the grasp site (push.py)


@dataclass
class Scene:
    cfg: SceneConfig
    model: mujoco.MjModel
    block_half: np.ndarray  # (n,)
    goal: np.ndarray  # (3,) stack location on the table top
    order: list  # block indices, bottom to top (largest first)
    obstacle_boxes: list  # (pos, yaw, half) of every obstacle box
    arm_q: np.ndarray  # qpos indices of the 7 arm joints
    arm_v: np.ndarray  # dof indices of the 7 arm joints
    finger_q: np.ndarray
    block_q: np.ndarray  # qpos start index of each block's free joint
    block_v: np.ndarray
    site: int  # grasp site id, between the fingertips
    kind: np.ndarray  # per geom: 0 table/floor, 1 robot, 2 block, 3 obstacle
    geom_block: np.ndarray  # per geom: block index or -1
    link0_geoms: np.ndarray
    physics: dict  # the physical parameters in use; hidden from the policy's observation


def _rect_dist(p, rect):
    """Distance from point p to an oriented rectangle (cx, cy, yaw, hx, hy)."""
    cx, cy, yaw, hx, hy = rect
    c, s = np.cos(yaw), np.sin(yaw)
    dx, dy = p[0] - cx, p[1] - cy
    lx, ly = abs(c * dx + s * dy) - hx, abs(-s * dx + c * dy) - hy
    return float(np.hypot(max(lx, 0), max(ly, 0)))


def _obstacle(kind, rng):
    """Returns (footprint rect, list of boxes (pos, yaw, half))."""
    cx, cy = rng.uniform(0.3, 0.7), rng.uniform(-0.38, 0.38)
    yaw = rng.uniform(-np.pi / 2, np.pi / 2)
    if kind == "box":
        hx, hy = rng.uniform(0.03, 0.05, 2)
        hz = rng.uniform(0.04, 0.10)
        return (cx, cy, yaw, hx, hy), [((cx, cy, hz), yaw, (hx, hy, hz))]
    if kind == "wall":
        hx, hy, hz = rng.uniform(0.08, 0.14), 0.01, rng.uniform(0.06, 0.12)
        return (cx, cy, yaw, hx, hy), [((cx, cy, hz), yaw, (hx, hy, hz))]
    if kind == "shelf":
        w, d, h, t = 0.12, 0.08, rng.uniform(0.22, 0.30), 0.008
        c, s = np.cos(yaw), np.sin(yaw)
        boxes = [((cx + sgn * w * c, cy + sgn * w * s, h / 2), yaw, (t, d, h / 2)) for sgn in (-1, 1)]
        boxes += [((cx, cy, z), yaw, (w + t, d, t)) for z in (h / 2, h + t)]
        return (cx, cy, yaw, w + t, d), boxes
    raise ValueError(f"unknown obstacle kind {kind!r}; use 'box', 'wall' or 'shelf'")


def _layout(cfg):
    rng = np.random.default_rng(cfg.seed)
    for _ in range(200):
        rects, boxes = [], []
        for kind in cfg.obstacles:
            rect, bs = _obstacle(kind, rng)
            radius = np.hypot(rect[3], rect[4])
            if np.hypot(rect[0], rect[1]) - radius < 0.25:
                break  # too close to the robot base
            if any(np.hypot(rect[0] - r[0], rect[1] - r[1]) < radius + np.hypot(r[3], r[4]) for r in rects):
                break  # overlaps another obstacle (bounding circles, so slightly conservative)
            rects.append(rect)
            boxes += bs
        else:
            pts = []  # goal first, then blocks
            for i in range(cfg.n_blocks + 1):
                for _ in range(100):
                    p = np.array([rng.uniform(*X_RANGE), rng.uniform(*Y_RANGE)])
                    if (np.linalg.norm(p) <= MAX_REACH
                            and all(_rect_dist(p, r) >= OBSTACLE_CLEARANCE for r in rects)
                            and all(np.linalg.norm(p - q) >= (GOAL_SPACING if j == 0 else BLOCK_SPACING)
                                    for j, q in enumerate(pts))):
                        pts.append(p)
                        break
            if len(pts) == cfg.n_blocks + 1:
                half = rng.uniform(*cfg.block_half, cfg.n_blocks)
                yaws = rng.uniform(-np.pi, np.pi, cfg.n_blocks)
                return boxes, pts[0], pts[1:], half, yaws
    raise RuntimeError(f"could not place {cfg.n_blocks} blocks around obstacles {cfg.obstacles} (seed {cfg.seed})")


def _yaw_quat(yaw):
    return [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]


def make_scene(cfg: SceneConfig = SceneConfig()) -> Scene:
    boxes, goal, block_xy, half, yaws = _layout(cfg)
    spec = mujoco.MjSpec.from_file(str(PANDA_XML))
    for key in list(spec.keys):
        spec.delete(key)  # the 9-value home keyframe no longer matches once blocks add free joints
    start = [*HOME_Q, 0.04, 0.04]
    for i in range(cfg.n_blocks):
        start += [*block_xy[i], half[i], *_yaw_quat(yaws[i])]
    spec.add_key(name="home", qpos=start, ctrl=[*HOME_Q, 255])  # "Load key" in the viewer restarts the episode
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10  # firmer friction so grasped blocks do not creep
    spec.body("hand").add_site(name="grasp", pos=[0, 0, 0.103])
    # the stock gripper servo is 100 N/m, about 1 N of pinch per finger on a 5 cm cube, and carried blocks slip;
    # 1000 N/m gives roughly 12 N per finger, still well under the hand's rated grasp force
    grip = spec.actuator("actuator8")
    grip.gainprm[0] *= 10
    grip.biasprm[1:3] *= 10
    if cfg.rod:  # priority 2: the rod's friction, not the block's, is used where they touch
        spec.body("hand").add_geom(name="rod", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[ROD_RADIUS, 0.04, 0],
                                   pos=[0, 0, 0.103 + ROD_TIP - 0.04], friction=[0.3, 0.005, 0.0001], priority=2,
                                   mass=0.02, rgba=[0.8, 0.8, 0.85, 1])
    for body in spec.bodies[1:]:
        body.gravcomp = 1  # gravity compensation, as the arm's own controller provides; without it the servos sag ~8 mm

    spec.stat.center, spec.stat.extent = [0.45, 0, 0.12], 1.1  # default camera, for the viewer and for renders
    spec.visual.global_.azimuth, spec.visual.global_.elevation = 145, -25
    w = spec.worldbody
    w.add_light(pos=[0.4, 0, 2.0], dir=[0, 0, -1], diffuse=[0.7, 0.7, 0.7])
    w.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], pos=[0, 0, -0.5],
               rgba=[0.25, 0.27, 0.3, 1])
    w.add_geom(name="table", type=BOX, size=[0.55, 0.65, 0.25], pos=[0.3, 0, -0.25], rgba=[0.72, 0.62, 0.5, 1])
    w.add_site(name="goal", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.04, 0.001, 0], pos=[*goal, 0.001],
               rgba=[0.1, 0.9, 0.1, 0.6])
    for i, (pos, yaw, size) in enumerate(boxes):
        w.add_geom(name=f"obstacle{i}", type=BOX, pos=pos, quat=_yaw_quat(yaw), size=size, rgba=[0.35, 0.35, 0.4, 1])
    for i in range(cfg.n_blocks):
        b = w.add_body(name=f"block{i}", pos=[*block_xy[i], half[i]], quat=_yaw_quat(yaws[i]))
        b.add_freejoint()
        # condim 4 adds torsional friction, so a pinched cube cannot pivot about the finger axis when the arm stops
        # priority 1: the block's friction is used in contacts, not the larger of the two surfaces' values
        b.add_geom(name=f"block{i}", type=BOX, size=[half[i]] * 3, mass=0.08, condim=4, friction=[1, 0.02, 0.0001],
                   priority=1, rgba=[*COLORS[i % len(COLORS)], 1])
    m = spec.compile()

    n = cfg.n_blocks
    physics = {"block_mass": np.full(n, 0.08), "block_friction": np.ones(n), "grip_stiffness": 1.0,
               "joint_damping": 1.0}
    if cfg.randomize:  # ranges are a choice, not measurements of any real setup
        rng = np.random.default_rng([cfg.seed, 1])  # own stream: the layout stays the same as without randomize
        physics = {"block_mass": 0.08 * rng.uniform(0.5, 2.0, n), "block_friction": rng.uniform(0.5, 1.2, n),
                   "grip_stiffness": rng.uniform(0.5, 1.5), "joint_damping": rng.uniform(0.7, 1.3)}
    for i in range(n):
        body, scale = m.body(f"block{i}").id, physics["block_mass"][i] / 0.08
        m.body_mass[body] *= scale
        m.body_inertia[body] *= scale
        m.geom_friction[m.geom(f"block{i}").id, 0] = physics["block_friction"][i]
    m.actuator_gainprm[7, 0] *= physics["grip_stiffness"]
    m.actuator_biasprm[7, 1:3] *= physics["grip_stiffness"]
    m.dof_damping[:7] *= physics["joint_damping"]

    kind = np.zeros(m.ngeom, int)
    geom_block = np.full(m.ngeom, -1)
    robot_root = m.body("link0").id
    for g in range(m.ngeom):
        name = m.geom(g).name
        if m.body_rootid[m.geom_bodyid[g]] == robot_root:
            kind[g] = 1
        elif name.startswith("block"):
            kind[g], geom_block[g] = 2, int(name[5:])
        elif name.startswith("obstacle"):
            kind[g] = 3
    joint = lambda n: m.joint(n).id
    arm = [joint(f"joint{i}") for i in range(1, 8)]
    fingers = [joint("finger_joint1"), joint("finger_joint2")]
    blocks = [m.body(f"block{i}").jntadr[0] for i in range(cfg.n_blocks)]
    return Scene(
        cfg=cfg, model=m, block_half=half, goal=np.array([*goal, 0.0]),
        order=[int(i) for i in np.argsort(-half)], obstacle_boxes=boxes,
        arm_q=m.jnt_qposadr[arm], arm_v=m.jnt_dofadr[arm], finger_q=m.jnt_qposadr[fingers],
        block_q=m.jnt_qposadr[blocks], block_v=m.jnt_dofadr[blocks], site=m.site("grasp").id,
        kind=kind, geom_block=geom_block, link0_geoms=np.flatnonzero(m.geom_bodyid == robot_root),
        physics=physics,
    )
