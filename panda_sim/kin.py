"""Kinematic tools on a scratch copy of the scene: IK, collision checking and a joint-space planner."""
import copy

import mujoco
import numpy as np

from .scene import HOME_Q, Scene

SAFETY_MARGIN = 0.015  # metres kept between the arm and obstacles/blocks when planning


def down_rot(yaw, tilt=0.0):
    """Grasp-site rotation: gripper pointing down, fingers closing along the direction at angle yaw + 90 deg,
    then leaned by `tilt` rad about the finger axis (the pads stay flat on the same two faces of a cube).
    The third column is the approach direction."""
    c, s, ct, st = np.cos(yaw), np.sin(yaw), np.cos(tilt), np.sin(tilt)
    return np.array([[c, s, 0], [s, -c, 0], [0, 0, -1.0]]) @ np.array([[ct, 0, st], [0, 1, 0], [-st, 0, ct]])


class Kin:
    def __init__(self, scene: Scene, seed=0):
        self.s = scene
        self.m = copy.copy(scene.model)
        self.m.geom_margin[scene.kind >= 2] = SAFETY_MARGIN
        self.d = mujoco.MjData(self.m)
        self.rng = np.random.default_rng(seed)
        self.lo, self.hi = self.m.jnt_range[self.m.dof_jntid[scene.arm_v]].T
        self.d.qpos[scene.finger_q] = 0.04
        self.allowed = set()
        self.allowed = set(self._contacts(HOME_Q, None))  # e.g. the base resting on the table

    def set_blocks(self, pos, quat):
        for i, a in enumerate(self.s.block_q):
            self.d.qpos[a:a + 3], self.d.qpos[a + 3:a + 7] = pos[i], quat[i]

    def fk(self, q):
        """Grasp-site position and 3x3 rotation at arm configuration q."""
        self.d.qpos[self.s.arm_q] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.s.site].copy(), self.d.site_xmat[self.s.site].reshape(3, 3).copy()

    def ik(self, pos, yaw, q0, tilt=0.0, iters=200, tol=1e-4):
        """Damped least squares to a grasp pose (top-down unless tilted). Returns q, or None if not converged."""
        q, target = np.array(q0, float), down_rot(yaw, tilt)
        jac = np.zeros((6, self.m.nv))
        quat, err = np.zeros(4), np.zeros(6)
        for _ in range(iters):
            p, R = self.fk(q)
            err[:3] = pos - p
            mujoco.mju_mat2Quat(quat, (target @ R.T).flatten())
            mujoco.mju_quat2Vel(err[3:], quat, 1.0)
            if np.linalg.norm(err) < tol:
                return q
            mujoco.mj_comPos(self.m, self.d)
            mujoco.mj_jacSite(self.m, self.d, jac[:3], jac[3:], self.s.site)
            J = jac[:, self.s.arm_v]
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
            q = np.clip(q + dq * min(1.0, 0.3 / (np.linalg.norm(dq) + 1e-9)), self.lo, self.hi)
        return None

    def _contacts(self, q, held, ignore=None):
        """Geom pairs in (margin-inflated) contact that involve the arm or the held block."""
        s, d = self.s, self.d
        p, R = self.fk(q)
        if held is not None:  # carry the block with the hand: held = (block index, pos and rot in the site frame)
            i, rel_p, rel_R = held
            a = s.block_q[i]
            saved = d.qpos[a:a + 7].copy()
            d.qpos[a:a + 3] = p + R @ rel_p
            mujoco.mju_mat2Quat(d.qpos[a + 3:a + 7], (R @ rel_R).flatten())
            mujoco.mj_kinematics(self.m, d)
        mujoco.mj_collision(self.m, d)
        out = []
        for c in d.contact[:d.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            robot = s.kind[g1] == 1, s.kind[g2] == 1
            is_held = [held is not None and s.geom_block[g] == held[0] for g in (g1, g2)]
            if not (any(robot) or any(is_held)) or (g1, g2) in self.allowed:
                continue
            if ignore is not None and ignore in (s.geom_block[g1], s.geom_block[g2]):
                continue
            if (robot[0] and is_held[1]) or (robot[1] and is_held[0]):
                continue  # fingers on the block they carry
            out.append((g1, g2))
        if held is not None:
            d.qpos[a:a + 7] = saved  # the block is only carried for this one check
        return out

    def in_collision(self, q, held=None, ignore=None):
        """True if the arm (and the held block, if any) touches anything. `ignore`: a block index to leave out."""
        return bool(self._contacts(q, held, ignore))

    # shortcut: sampled every `res` rad (about 1.5 cm of hand travel), so an edge can still dip slightly into the
    # safety margin between samples; use a swept or continuous check if the margin must be a hard guarantee
    def edge_free(self, a, b, held=None, res=0.02):
        n = max(1, int(np.ceil(np.abs(b - a).max() / res)))
        return not any(self.in_collision(a + (b - a) * k / n, held) for k in range(1, n + 1))

    def plan(self, q0, q1, held=None, iters=2000, step=0.3):
        """Collision-free joint path from q0 to q1 (straight line if free, else RRT-Connect). None on failure."""
        free = lambda a, b: self.edge_free(a, b, held)
        if self.in_collision(q0, held) or self.in_collision(q1, held):
            return None
        if free(q0, q1):
            return [q0, q1]
        lo = np.maximum(self.lo, np.minimum(q0, q1) - 1.0)
        hi = np.minimum(self.hi, np.maximum(q0, q1) + 1.0)

        def extend(tree, target):
            nodes, parents = tree
            i = int(np.argmin(np.linalg.norm(np.array(nodes) - target, axis=1)))
            delta = target - nodes[i]
            dist = np.linalg.norm(delta)
            q = target if dist <= step else nodes[i] + delta * step / dist
            if not free(nodes[i], q):
                return None
            nodes.append(q)
            parents.append(i)
            return len(nodes) - 1

        def trace(tree, i):
            out = []
            while i >= 0:
                out.append(tree[0][i])
                i = tree[1][i]
            return out

        trees = [([q0], [-1]), ([q1], [-1])]
        for it in range(iters):
            ta, tb = trees[it % 2], trees[1 - it % 2]
            ia = extend(ta, self.rng.uniform(lo, hi))
            if ia is None:
                continue
            while (ib := extend(tb, ta[0][ia])) is not None:
                if np.array_equal(tb[0][ib], ta[0][ia]):
                    path = trace(ta, ia)[::-1] + trace(tb, ib)[1:]
                    if it % 2:
                        path.reverse()
                    return self._shortcut(path, free)
        return None

    def _shortcut(self, path, free, tries=60):
        for _ in range(tries):
            if len(path) <= 2:
                break
            i, j = sorted(self.rng.integers(0, len(path), 2))
            if j - i > 1 and free(path[i], path[j]):
                path = path[:i + 1] + path[j:]
        return path
