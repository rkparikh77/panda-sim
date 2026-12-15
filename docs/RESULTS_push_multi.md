# Results: several pushes to a target pose, and a shift in table friction

Plan and predictions: `PLAN_push_multi.md`, committed before any study seed ran. Simulation only. 200 trials per
run (seeds 90000 to 90199); learned-model figures are means over three training seeds. Reproduce with
`python -m panda_sim.push multi` (about 45 minutes on 15 cores; it skips results already in
`data/push_multi_results.json`, so delete that file first). Reviewed independently; see the last section.

## Short version

- **When the planner looks after every push, model accuracy buys little.** At the training friction all three models
  use about six pushes and end 0.6 to 0.8 mm from the target on average. They do differ in how often they finish
  within 1 mm and 1 degree: network 68%, analytical 80%, residual 85%. The more accurate network finishes less
  often than the analytical model.
- **When it cannot look, the model decides the outcome.** Planning the whole sequence on its own predictions, the
  analytical model's rod ran into the block in 75% of trials, the network's in 6%, the residual's in 1%. Median
  distance left: 29 mm, 1.1 mm and 0.7 mm.
- **A shift in table friction costs the learned models most of their accuracy in rotation.** At friction 0.25 or
  0.6 the network and the residual, trained at 0.4, both make about 2.1 degrees of rotation error on one push, six
  to ten times their error at 0.4 and level with each other. The analytical model given the true friction makes
  0.4 and 0.8 degrees. Blind, the learned models then collide in 38 to 46% of trials.
- Of nine predictions, six held, two were wrong and one depends on how "within 25%" is read.

## One push: prediction error

Mean translation error (mm) and mean absolute rotation error (degrees) on 1,000 test pushes per friction. Every
model except "told" is as built or trained for friction 0.4.

| Model | Friction 0.4 | 0.25 | 0.6 |
|---|---|---|---|
| No motion | 25.30, 4.47 | 25.51, 2.41 | 23.28, 6.55 |
| Analytical | 2.86, 0.62 | 2.04, 1.62 | 3.31, 2.66 |
| Analytical, told the friction | | 2.43, 0.38 | 2.76, 0.84 |
| Network | 0.73, 0.34 | 1.47, 2.10 | 1.01, 2.14 |
| Residual | 0.35, 0.21 | 1.19, 2.08 | 0.95, 2.15 |

The stage 1 ordering repeats on the new pushes at 0.4. Under the shift the learned models keep a lead in
translation. In rotation they fall behind the analytical model that knows the friction at both values, and behind
the one that does not at 0.25; at 0.6 they still beat the latter (2.14 against 2.66 degrees). Telling the
analytical model the friction cuts its rotation error by about 70% at both. Its translation gets worse at 0.25
(2.43 against 2.04 mm) and better at 0.6 (2.76 against 3.31 mm).

## Replanning after every push

| Friction | Model | Ended within 1 mm and 1 deg | Stalled | Used all 15 pushes | Mean pushes | Mean distance left, mm | Mean turn left, deg |
|---|---|---|---|---|---|---|---|
| 0.4 | Analytical | 80.0% | 20.0% | 0.5% | 5.77 | 0.60 | 1.18 |
| 0.4 | Network | 68.2% | 31.2% | 1.2% | 5.88 | 0.82 | 0.49 |
| 0.4 | Residual | 85.3% | 14.7% | 0.0% | 5.59 | 0.60 | 0.57 |
| 0.25 | Analytical | 50.0% | 46.0% | 4.0% | 7.64 | 0.54 | 3.98 |
| 0.25 | Analytical, told | 28.5% | 71.5% | 0.0% | 5.52 | 0.48 | 10.81 |
| 0.25 | Network | 59.5% | 29.8% | 12.3% | 8.95 | 0.75 | 1.85 |
| 0.25 | Residual | 61.2% | 36.8% | 2.7% | 7.72 | 0.57 | 2.08 |
| 0.6 | Analytical | 73.5% | 26.5% | 0.0% | 6.05 | 0.58 | 0.87 |
| 0.6 | Analytical, told | 93.5% | 6.5% | 0.0% | 5.82 | 0.65 | 0.36 |
| 0.6 | Network | 71.5% | 28.5% | 0.2% | 5.90 | 0.79 | 0.44 |
| 0.6 | Residual | 84.8% | 15.2% | 0.0% | 5.84 | 0.67 | 0.55 |

No trial collided or was out of reach. "Stalled" means no push was predicted to help. The network at 0.25 also ran
out of pushes in 12.3% of trials. (A few trials reach the tolerance on the 15th push and are counted in both the
first and third share.) At 0.4 the residual finishes more often than the network for every training seed. The
analytical model has one run; its 80.0% against the residual's 85.3% is a gap of about 1.5 standard errors, so
that order is not established.

**At friction 0.25 the chooser itself gets stuck.** At low table friction the block turns less for each millimetre
it is pushed. With the turn weight chosen in the pilot at 0.4, often no single push is worth making once the
distance is closed and only the turn is left. The model told the friction predicts that and stops, with 10.8
degrees left on average. The model not told overestimates turning, keeps pushing and sometimes gets there. On 12
pilot-range trials (seeds 1400 to 1411) the told model stalled in 11, and the reviewer found that in none of those
11 states did any of the 300 candidates truly lower the cost. An oracle choosing by true outcomes stalled in 8 of
the 12 (2 of 12 at friction 0.4). So "told does worse" is mostly the greedy one-push chooser and its weight, not
knowledge of the friction doing harm; 12 trials are too few to rule out some part played by the model.

## Blind: the whole sequence planned on the model's own predictions

| Friction | Model | No collision | Truly within 1 mm and 1 deg | Distance left, mean / median, mm | Turn left, mean / median, deg |
|---|---|---|---|---|---|
| 0.4 | Analytical | 25.0% | 2.5% | 33.69 / 29.02 | 8.60 / 6.20 |
| 0.4 | Network | 94.5% | 24.8% | 2.65 / 1.13 | 1.73 / 0.94 |
| 0.4 | Residual | 99.0% | 59.0% | 0.94 / 0.67 | 0.95 / 0.56 |
| 0.25 | Analytical | 34.0% | 1.5% | 23.50 / 17.20 | 13.01 / 10.49 |
| 0.25 | Analytical, told | 34.5% | 2.0% | 28.94 / 25.93 | 14.44 / 12.47 |
| 0.25 | Network | 55.2% | 1.7% | 13.65 / 6.79 | 12.68 / 11.56 |
| 0.25 | Residual | 53.8% | 3.2% | 13.63 / 6.46 | 12.69 / 11.89 |
| 0.6 | Analytical | 19.5% | 0.5% | 39.02 / 35.22 | 9.76 / 8.33 |
| 0.6 | Analytical, told | 35.5% | 4.0% | 28.90 / 22.21 | 6.16 / 4.87 |
| 0.6 | Network | 55.0% | 2.8% | 13.86 / 6.13 | 7.95 / 7.22 |
| 0.6 | Residual | 62.5% | 6.0% | 12.19 / 3.36 | 8.04 / 7.48 |

A collision means the rod's next start, 5 mm clear of where the planner believed the block was, lay inside the
real block; the trial ends there, so the distance left in those trials is where the block was when it ended.
At 0.4 this arm separates all three models. Under the shift no model is usable blind: knowing the friction
does not rescue the analytical model, whose translation error is still 2.4 to 2.8 mm a push.

## Predictions

| | Prediction | Result |
|---|---|---|
| M1 | Replanning, 0.4: all stop in at least 70% of trials, within 10 points of each other; mean distances within 0.2 mm | **Wrong.** The network ended within tolerance in 68.2%, 17.1 points below the residual; distances span 0.22 mm. |
| M2 | Replanning, 0.4: mean pushes within 0.5 of each other | **Held.** 5.59 to 5.88. |
| M3 | Blind, 0.4: collision-free trials: analytical under 30%, network over 60%, residual over 80% | **Held.** 25.0%, 94.5%, 99.0%. |
| M4 | Blind, 0.4: median distance residual < network < analytical; residual under 3 mm, network under 5 mm | **Held.** 0.67, 1.13, 29.02 mm. |
| S1 | One push, shifted: rotation error of every model built for 0.4 at least doubles | **Held.** Smallest rise is the analytical model at 0.25, 2.6 times. |
| S2 | One push, shifted: told has at least 30% less rotation error than not told, and beats both learned models | **Held.** 0.38 against 1.62 and 0.84 against 2.66 degrees; learned models about 2.1. |
| S3 | One push, shifted: the three models built for 0.4 within 25% of each other in rotation; residual's translation lead over the network under 20% | **Depends on the reading; not counted as held.** At 0.6 both parts hold. At 0.25, measured against the larger error the gaps are 23% and 19% (held); measured against the smaller, 30% and 24% (wrong). The plan did not say which. |
| S4 | Replanning, shifted: share within tolerance within 10 points of the share at 0.4, pushes up by less than 1 | **Wrong.** It holds at 0.6, but at 0.25 pushes rose by 1.9 to 3.1 for every model, and the share fell by 30 (analytical), 9 (network) and 24 points (residual). |
| S5 | Blind, shifted: network and residual each lose at least 20 collision-free points; told still under 40% | **Held.** Losses of 36 to 45 points; told 34.5% and 35.5%. |

By the plan's rule, question 1 is answered "yes, when the planner cannot look" (M3 and M4 held). "Not with
replanning" is not supported as the plan defined it: pushes and final distance barely differ (M2), but the share
of trials that finish does (M1).

Not all held predictions were blind. The pilot had already shown the analytical model colliding in 25 of 30 blind
trials (part of M3) and the friction shift moving outcomes by about 2.3 degrees, which nearly settles S1.

## Limits

- The ground truth is MuJoCo's contact model. Nothing here says how these models would do on real pushes.
- Greedy one-push lookahead with a turn weight tuned at friction 0.4; the stalls, and the whole replanning
  result at 0.25, depend on it. Why the network stalls twice as often as the residual at 0.4 was not
  investigated.
- The arm is placed at the start of each push, not driven there. A blind collision is detected by geometry and
  ends the trial; the contact is not simulated.
- One object, one pusher, exact state, one network size, table friction only (the rod's is unchanged). The
  residual under shift keeps the 0.4 analytical model; a residual on the told model was not tried.
- The analytical model has one run per condition; the learned models three training seeds on the same 200 trials.
- The analytical and oracle results with replanning at 0.4 were seen in the pilot on other seeds, so M1 and M2
  were not blind for the analytical model.
- The learned models were trained on the pose 0.3 s after a push, but the multi-push loop reads it a second later;
  the block creeps 0.27 mm on average in between (reviewer's measurement). This handicaps the learned models
  slightly: the residual's one-push error becomes 0.44 instead of 0.32 mm on the reviewer's sample. A 60-trial
  check did not change a conclusion.
- Planning integrates the analytical model in 5 substeps per control step, the training data in 20. On 200 test
  pushes the two differ by 0.018 mm on average and 0.57 mm at most, not the 3 micrometres the plan quotes from one
  push.
- Repeating a push from the same measured pose can end up to 1.3 mm from the live run (median of the per-trial
  maximum 0.1 to 0.4 mm; reviewer's measurement, cause not traced), so the 1 mm tolerance is close to the
  simulation's own repeatability.

## Review

An independent reviewer recomputed this study on 15 December 2026 with separate scoring code. Confirmed: every
table cell; 452 trials replayed with no mismatch, including all six learned models retrained from scratch; the
sampled data rows regenerate exactly and used the stated frictions; no seed overlap; no model sees an outcome and
the blind planner never uses a measurement; the plan is unchanged since its commit. Corrected above after the
review: S4 had been scored "half" and S3 scored with two definitions at once; the pilot's influence on S1 and M3
was not disclosed; "the model matters little" ignored the share of finished trials; "almost all stalled" was false
for the network at 0.25; two statements about the shift did not hold at 0.6; and the last three limits were missing.

Not reviewed: the remaining 8,748 saved trials were not replayed; the analytical model was not checked against its
source paper again; why the network finishes less often than the analytical model was not investigated.
