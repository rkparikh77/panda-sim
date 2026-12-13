# Results: analytical, learned and residual push models

Run 13 December 2026 against `PLAN_push_models.md` (committed first, as `3f7f7a6`). Simulation only. Reproduce
with `python -m panda_sim.push` (about five minutes; data cached under `data/`).

## Headline

The published ordering reproduces in this simulator: a learned correction on the analytical push model beats a
network alone, which beats the analytical model alone. With 1,000 pushes or more the correction reaches the
simulator's own repeatability, so there is nothing left to learn in this setting. One part of the published
picture did not appear: the correction's lead over the network was not larger with little data.

## Numbers

Mean translation error (mm) and mean absolute rotation error (degrees) over 1,000 test pushes of 0.5 s. Learned
models are the mean of three training seeds; the seeds differ by at most 0.06 mm and 0.06 degrees at 300 pushes
or more.

| Model | Training pushes | Translation, mm | % of no motion | Rotation, deg | % of no motion |
|---|---|---|---|---|---|
| No motion | none | 30.99 | 100 | 5.96 | 100 |
| Analytical | none | 4.26 | 13.7 | 3.04 | 51 |
| Network | 100 | 1.71 | 5.5 | 0.93 | 16 |
| Network | 300 | 0.91 | 2.9 | 0.49 | 8 |
| Network | 1,000 | 0.78 | 2.5 | 0.39 | 7 |
| Network | 3,000 | 0.83 | 2.7 | 0.41 | 7 |
| Residual | 100 | 1.27 | 4.1 | 0.57 | 10 |
| Residual | 300 | 0.57 | 1.8 | 0.35 | 6 |
| Residual | 1,000 | 0.40 | 1.3 | 0.29 | 5 |
| Residual | 3,000 | 0.42 | 1.3 | 0.28 | 5 |
| Floor (same push, block start moved 0.1 mm; 200 pushes) | | 0.35 | 1.1 | 0.27 | 5 |

Held out: trained on 300 pushes with the contact within 0.4 of the half-width from the face centre and the
direction within 15 degrees of the normal, tested on the 766 test pushes outside that region.

| Model | Translation, mm | Rotation, deg |
|---|---|---|
| No motion | 30.11 | 6.81 |
| Analytical | 4.75 | 3.45 |
| Network | 2.17 | 0.97 |
| Residual | 1.56 | 0.46 |

## Predictions against results

| | Prediction | Result |
|---|---|---|
| P1 | Analytical at 10 to 16% (translation) and 50 to 80% (rotation) of no motion | **Held.** 13.7% and 51%. |
| P2 | At 3,000 pushes the network beats the analytical model, under 1.2 mm and 1.0 degree | **Held.** 0.83 mm, 0.41 degrees. |
| P3 | At 3,000 pushes the residual is no worse than the network | **Held, with room.** 0.42 against 0.83 mm, 0.28 against 0.41 degrees. |
| P4 | At 100 pushes the network is worse than the analytical model, and the residual beats the network by 30% | **Wrong on both counts.** The network at 100 pushes is already at 1.71 mm against 4.26; the residual leads by 26%. |
| P5 | Held out, the residual beats the network by at least 20% on both | **Held.** 28% and 52%. |
| P6 | No model gets within twice the floor | **Wrong.** The residual at 1,000 pushes is at 1.2 times the floor in translation and 1.05 times in rotation. |

By the rule fixed in the plan (P2, P3 and one of P4, P5) the claim counts as reproduced.

## What the numbers say

- **Analytical model first, then data.** With nothing fitted the analytical model removes 86% of the translation
  error but only half of the rotation error. A network needs fewer than 100 pushes to pass it.
- **The residual halves the network's error at every size from 300 up**, and reaches at 300 pushes what the
  network does not reach at 3,000.
- **The lead does not grow as data shrinks.** Residual error over network error, translation: 0.74 at 100
  pushes, 0.62 at 300, 0.51 at 1,000, 0.50 at 3,000. Kloss et al. report the analytical model helping most with
  little data; here it helps most with more. Their setting differs (real data, perception in the loop).
- **Outside the training region the residual holds up better in rotation** (0.46 against 0.97 degrees) than in
  translation (1.56 against 2.17 mm). Both learned models lose accuracy there; neither falls back to the
  analytical model's 4.75 mm.

## Limits

- The ground truth is MuJoCo's contact model. Nothing here says how any of these models would do on real pushes.
- One object shape, one pusher, one friction pair, exact state, one network size. Friction is fixed and hidden;
  no shift in friction was tested.
- Every model is given the rod's measured path, so arm tracking error is outside this comparison.
- Each network got about 3,000 gradient steps whatever the data size. The network is slightly worse at 3,000
  pushes than at 1,000 (0.83 against 0.78 mm), which suggests the budget, not the data, limits it there.
- The floor is from 200 pushes and one nudge size.
- The analytical model's torque-to-force ratio was chosen from two candidates on 40 pilot pushes; the
  uniform-pressure value from the paper would have given roughly 4.3 mm and 9.6 degrees there.
- No independent reviewer has recomputed these numbers.

## Next, if wanted

The models differ by far more than the floor (4.26 against 0.42 mm), so the plan's condition for the planning
stage is met: choose one open-loop push to bring the block to a target pose with each model, and score where the
block really ends.
