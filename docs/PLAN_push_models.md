# Plan: analytical, learned and residual push models

Written 13 December 2026, before any study data was collected. Simulation only. Pilot runs (seeds 1000 to 1139,
throwaway scripts) shaped the design and are reported below; no study seed has been run.

## What is being reproduced

Two published findings on planar pushing, both read in full (notes in `research_notes/`, not in the repo):

- Kloss, Schaal and Bohg (arXiv 1710.04102). With a lot of in-distribution data a network on ground-truth state
  slightly beats the analytical model (their Table I: 17.4% against 18.95% translation error, relative to
  predicting no motion). With little data, or on held-out push angles and contact points, using the analytical
  model helps.
- Ajay et al. (arXiv 1808.03246). A learned correction on top of an analytical model beats both the analytical
  model and a network alone (6.91 mm, 2.81 mm and 2.04 mm for physics, network and hybrid).

**Claim to reproduce, as a qualitative ordering in this simulator:** with enough data, residual <= network <
analytical; with little data or on held-out contact conditions, the residual's lead over the network grows.

This is a replication in simulation of a qualitative finding. The ground truth here is MuJoCo's contact model, not
the real pushes those papers used, and no state-based residual appears in Kloss et al. (their hybrid is learned
perception feeding the analytical model). It is not a new result.

## What the pilots changed

- **Pusher.** The closed gripper touches a block at up to 17 points on its top edge. The study uses a round rod,
  6 mm radius, fixed to the hand, friction 0.3 against the block, as the papers use a rod.
- **Table friction.** At the stacking value of 1.0 a cube pushed at mid-height is at its tipping limit and left the
  table on about a third of physics steps. The push scene uses 0.4.
- **Push length.** 0.5 s pushes of 2 to 6 cm. On 12 cm pushes the block slid off the rod in 16 of 40 pilots.
- **Analytical model.** Equations 1 to 10 of Kloss et al. need the ratio l of the block's largest friction torque
  to its largest friction force. Kloss et al. assume uniform pressure. MuJoCo supports a box at its four corners
  and adds torsional friction, so here l = sqrt(2) x half-width + torsional coefficient / sliding coefficient.
  Pilot, 40 pushes: uniform-pressure l gave 4.3 mm and 9.6 degrees, the corner l gave 2.4 mm and 2.1 degrees,
  against 18.4 mm and 3.1 degrees for predicting no motion. The study uses the corner l. Nothing is fitted.
- **Floor.** Moving the block's start by 0.1 mm changed the pilot outcome by 0.2 mm and 0.26 degrees (means).

## Design

- One push per episode. Block half-width 20 to 28 mm at a random place and yaw. The rod starts 5 mm clear of a
  point on one face, offset along the face by up to 0.8 of the half-width, and moves for 0.5 s at 0.04 to
  0.12 m/s in a direction within 30 degrees of the face normal. Then 0.3 s of rest.
- Every model predicts the block's displacement and turn (dx, dy, dyaw, in the block's starting frame) from the
  half-width, the rod's start in the block frame and the rod's measured path. The networks see the path as its
  net displacement.
- Models: no motion; analytical; network (MLP, 3 hidden layers of 128); residual (the same MLP predicting the
  analytical model's error, with the analytical prediction as extra input).
- Data: 3,000 training pushes (episode seeds 20000 on), 500 validation (30000 on), 1,000 test (40000 on). Training
  sizes 100, 300, 1,000, 3,000, three network seeds each.
- Held-out condition: train only on pushes with offset within 0.4 of the half-width and direction within 15
  degrees of the normal (at most 300 of them); test on the test pushes outside that region.
- Floor: the first 200 test pushes repeated with a 0.1 mm nudge.
- Metrics, as in Kloss et al.: mean translation error (mm) and mean absolute rotation error (degrees), also as a
  percentage of the no-motion error.
- Friction is fixed and is not an input. A friction shift would be a separate, later condition.

## Predictions

| | Prediction |
|---|---|
| P1 | Analytical: translation error 10 to 16% of no-motion, rotation error 50 to 80% (the pilot gave 13% and 66%). |
| P2 | At 3,000 pushes the network beats the analytical model on both metrics, under 1.2 mm and under 1.0 degree. |
| P3 | At 3,000 pushes the residual is no worse than the network (within 10%) on both metrics. |
| P4 | At 100 pushes the network is worse than the analytical model on translation, and the residual beats the network by at least 30% on translation. |
| P5 | Held out: the residual beats the network by at least 20% on both metrics. |
| P6 | No model gets within twice the floor on either metric. |

The claim counts as reproduced if P2, P3 and at least one of P4 and P5 hold.

## Not in this study

Planning a push to a target pose. It is added only if the models differ by more than the floor, as one open-loop
push chosen with each model.

## Stage 2: planning one push to a target pose

Added 13 December 2026 after the stage 1 results, before any planning trial was run.

- **Trial.** 200 trials (episode seeds 50000 on). A trial's block start and target come from one random push run
  in the simulator: the target is where the block really ended, so a single 0.5 s push that reaches it exists.
- **Candidates.** 300 random pushes from the same ranges as the study, plus the push that made the target. Every
  model scores the same 301.
- **Choosing.** Each model predicts the block's end pose for each candidate and takes the one with the lowest
  cost: distance to the target in metres plus 0.03 m per radian of turn error. The rod's path is not known
  before the push, so it is predicted from the commanded path with a first-order lag of 0.1 s (nothing fitted;
  on the validation pushes this path is within 0.75 mm of the measured one on average).
- **Models.** Analytical, network and residual, the last two trained once on the 3,000 training pushes (seed 0).
- **Score.** The chosen push is run in the simulator. Reported: mean distance (mm) and mean turn error (degrees)
  between where the block ends and the target, and how often a model chose the push that made the target. The
  error of doing nothing is the reference.

| | Prediction |
|---|---|
| Q1 | Mean distance to the target: residual < network < analytical. |
| Q2 | Residual under 1.0 mm and 0.7 degrees; analytical between 3 and 6 mm and between 2 and 4 degrees. |
| Q3 | The residual chooses the push that made the target in at least half the trials; the analytical model in under a quarter. |
