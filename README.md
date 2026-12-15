# panda-sim

A MuJoCo simulation of a Franka Panda arm stacking blocks on a table with obstacles. It is a testbed for
motion planning and obstacle avoidance: scenes are generated from a seed, a baseline controller stacks the
blocks, and your own planner or controller can replace it through a small observation/action interface.

Everything here is simulation. Nothing in this repository talks to robot hardware.

## Setup

```bash
uv venv --python 3.12 ~/.venvs/panda-sim
uv pip install --python ~/.venvs/panda-sim/bin/python -r requirements.txt
```

## Run

Run these from the repository root (the package is not installed, it is picked up from the current folder).

Open the viewer and watch the baseline stack blocks in a randomised scene with obstacles:

```bash
~/.venvs/panda-sim/bin/python -m panda_sim view --seed 3
```

In the viewer, double-click a body and Ctrl+right-drag to push it around; Space pauses. To restart the
episode, press Backspace or use Reset in the Simulation panel: the scene goes back to its start and the
policy runs again from the top. The result line is printed in the terminal one simulated second after the
policy finishes.

Run a batch of seeded scenes headless and print the success rate and collision counts:

```bash
~/.venvs/panda-sim/bin/python -m panda_sim eval --seeds 50
```

Save PNG frames of one episode (no window needed):

```bash
~/.venvs/panda-sim/bin/python -m panda_sim render --seed 3 --out frames
```

Run the tests:

```bash
~/.venvs/panda-sim/bin/python -m pytest -q
```

Options shared by all three commands:

| Option | Default | Meaning |
|---|---|---|
| `--blocks N` | 3 | number of blocks |
| `--obstacles LIST` | `box,wall,shelf` | comma list from `box`, `wall`, `shelf`; `''` for an empty table |
| `--policy P` | `baseline` | `baseline`, `none` (arm holds still, for free play), or `module:Class` |
| `--randomize` | off | draw block mass and friction, gripper stiffness and joint damping from the seed |

`eval` takes `--seeds N` and `--start S`; `view` and `render` take `--seed S`.

## Scenes

`SceneConfig(seed, n_blocks, block_half, obstacles)` fully determines a scene. The seed fixes the block
sizes (cubes, 4 to 5.6 cm), their positions and yaw, the goal marker (green disc) and the obstacles:
a box, a thin wall and a shelf with two boards, each with random size, position and yaw. Obstacles do not
overlap each other; blocks and the goal are kept 13 cm clear of obstacle footprints and within the arm's reach.

The task: stack every block on the goal marker, largest at the bottom (`obs["order"]`), without the arm or
any block touching an obstacle.

## Plugging in your own algorithm

A policy is any callable `policy(obs) -> action`. Return `None` when you are done. An optional
`reset(env)` method is called at the start of each episode.

`obs` is a dict of NumPy arrays:

| Key | Shape | |
|---|---|---|
| `q`, `dq` | 7 | arm joint positions and velocities |
| `grip_width` | scalar | distance between the fingers, 0 to 0.08 m |
| `ee_pos`, `ee_quat` | 3, 4 | grasp point between the fingertips (w, x, y, z) |
| `block_pos`, `block_quat`, `block_half` | n×3, n×4, n | block poses and half-sizes |
| `goal`, `order` | 3, n | where to stack, and block indices bottom to top |
| `obstacle_pos`, `obstacle_yaw`, `obstacle_half` | m×3, m, m×3 | every obstacle box |
| `t` | scalar | simulation time, s |
| `ik_ok` | bool | `False` if the last end-effector action's target was unreachable (the arm then holds still) |

An action is one of:

* an array of 8: seven joint position targets (rad) and the gripper opening from 0 (closed) to 1 (open);
* a dict `{"pos": [x, y, z], "yaw": rad, "grip": 0..1}`: a top-down pose for the grasp point, solved with IK.
  `yaw` defaults to the home yaw, `pi/2`.

Control runs at 50 Hz. Joint targets are rate-limited to 0.05 rad per step, so a far target is approached
rather than jumped to, and each command is ramped across the ten physics steps of a control step instead
of applied as a jump.

```python
# my_policy.py
import numpy as np

class Hover:
    def __call__(self, obs):
        if obs["t"] > 3:
            return None
        above = obs["block_pos"][obs["order"][0]] + [0, 0, 0.15]
        return {"pos": above, "yaw": np.pi / 2, "grip": 1.0}
```

```bash
~/.venvs/panda-sim/bin/python -m panda_sim eval --policy my_policy:Hover --seeds 10
```

`my_policy.py` goes in the repository root, or anywhere on `PYTHONPATH`.

From Python: `run_episode(StackEnv(SceneConfig(seed=3)), policy)` returns
`{"success", "stacked", "collision_steps", "collided", "steps", "seed"}`.

Planners usually need more than the observation. `panda_sim.kin.Kin(env.scene)` gives a kinematic copy of
the scene with `fk(q)`, `ik(pos, yaw, q0)`, `in_collision(q, held=None)`, `edge_free(a, b)` and
`plan(q0, q1)` (straight line if free, otherwise RRT-Connect with shortcutting). `env.model` is the
MuJoCo model if you want to build your own.

## Scoring

* `stacked`: every block within 2 cm (xy) and 1 cm (z) of its slot on the goal, at rest, and not touching the
  gripper, checked one second after the policy finishes.
* `collision_steps`: control steps in which the arm or a block touched an obstacle, or the arm (other than
  its base) touched the table. Counted from the simulated contacts at every physics step.
* `success`: `stacked` and `collision_steps == 0`.
* `limit_peaks`: the worst joint position, velocity, acceleration and torque of the episode, each divided by
  the limit published for the Panda (velocity 2.175 / 2.61 rad/s, acceleration 7.5 to 20 rad/s², torque
  87 / 12 Nm; source in `panda_sim/env.py`). A value over 1 is outside the limit. Acceleration is the
  change in velocity over a physics step. Torque is the servo torque plus gravity compensation as MuJoCo
  computes it before integration; treat it as approximate. An inverse-dynamics cross-check agreed in free
  motion (0.62× against 0.66×) but read up to 2.1× over whole episodes that include contact, and that
  difference is unresolved. Jerk and torque rate are not tracked. This is reported next to `success`, not
  folded into it.

## Randomised physics

`--randomize` (or `SceneConfig(randomize=True)`) draws, from the seed and without changing the layout:
block mass 40 to 160 g, block friction 0.5 to 1.2, gripper stiffness ×0.5 to ×1.5 and arm joint damping
×0.7 to ×1.3. The values are in `env.scene.physics` and are not in the observation. The ranges are a
choice made for this testbed, not measurements of any physical setup.

## Baseline

`panda_sim/baseline.py`: for each block, pick a gripper yaw, lean and arm posture whose approach to the block
and to the stack is collision-free (trying several IK seeds), move there along a collision-checked joint
path, close in, grasp, lift, carry and place. Top-down is tried first; if it is blocked, the gripper leans
0.5 or 0.9 rad from vertical about the finger axis, so the pads stay flat on the same two faces. It stops
and reports a reason rather than move through an obstacle.

Result on the default configuration (3 blocks; box, wall and shelf), seeds 0 to 199, MuJoCo 4.1.0:

| | top-down only (before) | with leaned grasps |
|---|---|---|
| success | 181 / 200 | 197 / 200 |
| success with `--randomize` | not run | 197 / 200 (the same three seeds fail) |
| episodes with a collision | 0 | 0 |
| stopped: no collision-free grasp | 19 | 3 (seeds 58, 142, 153) |
| episodes that used a leaned grasp | 0 | 16 |

Joint limits with leaned grasps, 200 seeds: velocity 0 episodes over (peak 0.46×), acceleration 0 (peak
0.79×), torque 0 (peak 0.86×), position 4 at 1.00× (IK solutions resting on a joint limit).

Two things learned on the way:

* Leaned grasps first exposed a collision: in one scene a carried block clipped the shelf because the arm
  lags its command by up to 0.1 rad at speed and cut a corner the plan had avoided. Transits now come to
  rest at each waypoint.
* An earlier version of the scene generator showed a small cube slipping out of the gripper during a long
  carry in 1 of 50 scenes, so grasp stability is not guaranteed.

Randomised physics did not change the score; on eight seeds, the worst corner of the range together
(friction 0.5, mass 160 g, gripper ×0.5) dropped top-down success from 8 to 5.

Correction: an earlier version of this README said the baseline exceeded the acceleration limit in almost
every episode, up to 8×. That was a logging error. The logger read MuJoCo's `data.qacc`, which under this
model's implicit integrator is the acceleration before the servo's velocity damping is applied and is
several times the realised value. Acceleration is now the measured change in velocity per physics step.

Known limits of the baseline: the lean is about one axis only (no grasps from fully sideways, which the
palm cannot do for a block on the table); obstacle geometry is taken from the simulator rather than
sensed; planning keeps a 1.5 cm margin and does not model servo tracking error, it only stops at waypoints;
paths are not optimised for length or time.

## Model changes

The Panda model is loaded unmodified from `third_party/franka_emika_panda` and adjusted in code
(`panda_sim/scene.py`), each for a measured reason:

* gravity compensation on the arm bodies: without it the position servos sag about 8 mm at full reach;
* gripper servo stiffness 100 → 1000 N/m: the stock value pinches a 5 cm cube with about 1 N per finger
  and carried blocks slipped;
* elliptic friction cones, `impratio` 10 and torsional friction on the blocks: without torsional friction a
  pinched cube pivots about the finger axis when the arm stops.

## Studies

Four small studies run on this testbed, each with its plan and predictions committed before the data
(`docs/PLAN_*.md`, `docs/RESULTS_*.md`):

* learned dynamics error by task phase on stacking (`python -m panda_sim.learn`, then `python -m panda_sim.report`):
  a classical model with a servo-lag term matched or beat the learned one in all but one phase;
* a search for a harder task: none of three candidates qualified;
* planar pushing with a round rod (`python -m panda_sim.push`; `SceneConfig(rod=True)` adds the rod to the hand):
  a learned correction on an analytical push model beat a network alone, which beat the analytical model alone in
  translation; `python -m panda_sim.push plan` then has each model choose one push to a target pose;
* several pushes to a target pose, and a shift in table friction (`python -m panda_sim.push multi`): with replanning
  after every push the models end about equally close; planned blind, the rod hit the block in 75% (analytical), 6%
  (network) and 1% (learned correction) of trials; at a table friction they were not trained on, the learned models
  made more rotation error than an analytical model given the true friction.

## Not included

ROS or Gazebo bridges, camera-based perception, learned policies, and robot hardware drivers.

## Third-party

`third_party/franka_emika_panda` is the Panda model from
[mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie) (commit `526cc49`), under its own
licence in that folder. This project is independent and not affiliated with the authors of that model or
with the robot's manufacturer.

## Licence

MIT for this project's own code and documents (see `LICENSE`). The third-party model keeps its Apache-2.0
licence.
