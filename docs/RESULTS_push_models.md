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

## Stage 2: planning one push to a target pose

Run 13 December 2026 against the stage 2 section of the plan (committed first, as `1520913`). Reproduce with
`python -m panda_sim.push plan`. 200 trials; each model chose among the same 301 candidate pushes, one of which
was the push that had made the target; the chosen push was then run in the simulator.

Distance and turn error between where the block ended and the target:

| Chosen with | Mean, mm | Mean, deg | 90th percentile, mm | Chose the push that made the target |
|---|---|---|---|---|
| Nothing done | 31.73 | 5.81 | | |
| Analytical | 2.00 | 2.63 | 4.87 | 37% |
| Network | 0.08 | 0.03 | 0.00 | 94.5% |
| Residual | 0.00 | 0.00 | 0.00 | 100% |

| | Prediction | Result |
|---|---|---|
| Q1 | Residual < network < analytical | **Held.** |
| Q2 | Residual under 1.0 mm and 0.7 degrees; analytical 3 to 6 mm and 2 to 4 degrees | **Half.** Residual held. The analytical model did better than predicted in distance (2.00 mm) and was in range in turn (2.63 degrees). |
| Q3 | Residual picks the target's push in at least half the trials, analytical in under a quarter | **Half.** Residual 100%; analytical 37%, not under 25%. |

**This test is too easy to separate the two learned models.** With 300 random candidates the nearest wrong push
is millimetres away from the right one, so any model accurate to well under that picks the right one, and the
simulator then repeats it exactly. The zeros are a property of the test, not evidence of a perfect model.

Outside the plan, run afterwards: the same trials with the target's own push removed, so every model must settle
for the best of 300 random pushes.

| Chosen with | Mean, mm | Mean, deg | 90th percentile, mm | 90th percentile, deg |
|---|---|---|---|---|
| Analytical | 2.93 | 4.29 | 5.42 | 8.98 |
| Network | 2.25 | 2.14 | 3.74 | 4.59 |
| Residual | 2.33 | 1.85 | 4.04 | 4.01 |

Here the spacing of the candidates sets the result, about 2.3 mm for everyone. The learned models still halve
the turn error of the analytical model, and they cannot be told apart from each other. A finer search over pushes
(optimising the push rather than sampling 300) would be needed to show the residual's stage 1 lead at task level.

Limits of stage 2: one trained model per kind (seed 0); targets are reachable by construction; one push, no
replanning; the rod path used for choosing is predicted with a lag model, the same for all three.

## Next, if wanted

- An independent recomputation of the numbers in all three studies.
- A finer push search, so the planning test can separate the learned models.
- A friction shift, the one condition where a model that cannot see friction should fail.
