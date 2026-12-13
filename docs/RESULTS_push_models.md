# Results: analytical, learned and residual push models

Run 13 December 2026 against `PLAN_push_models.md` (stage 1 committed first as `3f7f7a6`, stage 2 as `1520913`).
Simulation only. Reproduce with `python -m panda_sim.push` and `python -m panda_sim.push plan` (a few minutes
each; data cached under `data/`).

**Corrected after an independent review the same day.** The analytical model as first run used a wrong value for
one of its constants (see "Review"). The numbers below are from the corrected model; the first version's are
given beside them where they differ, because the predictions were written for the first version.

## Headline

The published ordering reproduces in this simulator: a learned correction on the analytical push model beats a
network alone, which beats the analytical model alone in translation. In rotation the corrected analytical
model, with nothing fitted, is better than the network trained on 100 pushes. One part of the published picture
did not appear in translation: the correction's lead over the network was not larger with little data.

## Stage 1: prediction

Mean translation error (mm) and mean absolute rotation error (degrees) over 1,000 test pushes of 0.5 s. Learned
models are the mean of three training seeds, which differ by at most 0.07 mm and 0.08 degrees, except the
residual at 100 pushes (0.25 mm).

| Model | Training pushes | Translation, mm | % of no motion | Rotation, deg | % of no motion |
|---|---|---|---|---|---|
| No motion | none | 30.99 | 100 | 5.96 | 100 |
| Analytical, first version | none | 4.26 | 13.7 | 3.04 | 51 |
| Analytical, corrected | none | 3.43 | 11.1 | 0.81 | 13.5 |
| Network | 100 | 1.71 | 5.5 | 0.93 | 16 |
| Network | 300 | 0.91 | 2.9 | 0.49 | 8 |
| Network | 1,000 | 0.78 | 2.5 | 0.39 | 7 |
| Network | 3,000 | 0.83 | 2.7 | 0.41 | 7 |
| Residual | 100 | 1.40 | 4.5 | 0.53 | 9 |
| Residual | 300 | 0.64 | 2.1 | 0.36 | 6 |
| Residual | 1,000 | 0.42 | 1.4 | 0.30 | 5 |
| Residual | 3,000 | 0.40 | 1.3 | 0.26 | 4 |
| Same push, block start moved 0.1 mm (200 pushes) | | 0.35 | 1.1 | 0.27 | 5 |

The residual on the first version of the analytical model scored 1.27, 0.57, 0.40 and 0.42 mm at the four sizes:
the correction changes the analytical row a lot and the residual rows little.

Held out: trained on 300 pushes with the contact within 0.4 of the half-width from the face centre and the
direction within 15 degrees of the normal, tested on the 766 test pushes outside that region.

| Model | Translation, mm | Rotation, deg |
|---|---|---|
| No motion | 30.11 | 6.81 |
| Analytical, corrected | 3.78 | 0.90 |
| Network | 2.18 | 0.97 |
| Residual | 1.52 | 0.45 |

### Predictions against results

| | Prediction | Result |
|---|---|---|
| P1 | Analytical at 10 to 16% (translation) and 50 to 80% (rotation) of no motion | **Half.** Translation 11.1%. Rotation 13.5%, far below the range. It held for the first version (51%) only because that model was wrong. |
| P2 | At 3,000 pushes the network beats the analytical model, under 1.2 mm and 1.0 degree | **Held.** 0.83 mm, 0.41 degrees against 3.43 and 0.81. |
| P3 | At 3,000 pushes the residual is no worse than the network | **Held, with room.** 0.40 against 0.83 mm, 0.26 against 0.41 degrees. |
| P4 | At 100 pushes the network is worse than the analytical model on translation, and the residual beats the network by 30% | **Wrong on both counts.** The network at 100 pushes is at 1.71 mm against 3.43; the residual leads by 18%. |
| P5 | Held out, the residual beats the network by at least 20% on both | **Held.** 30% and 53%. |
| P6 | No model gets within twice the 0.1 mm-nudge figure | **Wrong.** The residual at 3,000 pushes is at 1.14 times it in translation and 0.96 times in rotation. |

By the rule fixed in the plan (P2, P3 and one of P4, P5) the claim counts as reproduced.

### What the numbers say

- **A correctly derived analytical model is strong in rotation.** With nothing fitted it is at 0.81 degrees; the
  network needs between 100 and 300 pushes to pass it, and held out it is level with the network (0.90 against
  0.97). In translation the network passes it with fewer than 100 pushes.
- **The residual is ahead of the network at every size.** Residual error over network error, translation: 0.82
  at 100 pushes, 0.70 at 300, 0.53 at 1,000, 0.48 at 3,000. Rotation: 0.57, 0.74, 0.76, 0.62.
- **The lead with little data depends on the measure.** In translation it is smallest at 100 pushes; in rotation
  it is largest there. Kloss et al. report the analytical model helping most with little data; that appears
  here in rotation only. Their setting differs (real data, perception in the loop).
- **How close to repeatable.** Moving the block's start by 0.1 mm changes the outcome by 0.35 mm and 0.27
  degrees on average, and the residual's error is about that size. This is a yardstick for 0.1 mm of
  uncertainty in the state, not a lower bound on error: the simulator is deterministic, and a smaller nudge gives
  a smaller figure (0.25 mm at 0.01 mm, 0.10 mm at 0.001 mm; reviewer's measurement).

## Stage 2: planning one push to a target pose

200 trials; each model chose among the same 301 candidate pushes, one of which was the push that had made the
target; the chosen push was then run in the simulator. Distance and turn error between where the block ended and
the target:

| Chosen with | Mean, mm | Mean, deg | 90th percentile, mm | Chose the push that made the target |
|---|---|---|---|---|
| Nothing done | 31.73 | 5.81 | | |
| Analytical, first version | 2.00 | 2.63 | 4.87 | 37% |
| Analytical, corrected | 1.51 | 1.17 | 4.68 | 53.5% |
| Network | 0.08 | 0.03 | 0.00 | 94.5% |
| Residual | 0.00 | 0.00 | 0.00 | 100% |

| | Prediction | Result |
|---|---|---|
| Q1 | Residual < network < analytical | **Held.** |
| Q2 | Residual under 1.0 mm and 0.7 degrees; analytical 3 to 6 mm and 2 to 4 degrees | **Half.** Residual held. The analytical model did better than predicted on both (1.51 mm, 1.17 degrees). |
| Q3 | Residual picks the target's push in at least half the trials, analytical in under a quarter | **Half.** Residual 100%; analytical 53.5%. |

**This test is too easy to separate the two learned models.** With 300 random candidates the nearest wrong push
is millimetres away from the right one, so any model accurate to well under that picks the right one, and the
simulator then repeats it exactly. The zeros are a property of the test, not evidence of a perfect model.

Outside the plan, run afterwards: the same trials with the target's own push removed, so every model must settle
for the best of 300 random pushes.

| Chosen with | Mean, mm | Mean, deg | 90th percentile, mm | 90th percentile, deg |
|---|---|---|---|---|
| Analytical, corrected | 2.91 | 2.85 | 5.24 | 6.00 |
| Network | 2.25 | 2.14 | 3.74 | 4.59 |
| Residual | 2.31 | 1.86 | 3.98 | 4.01 |

Here the spacing of the candidates sets most of the result: 2.3 mm for the learned models, 2.9 mm for the
analytical one (the reviewer's check with the true outcome of every candidate, on 40 trials, gave 2.2 mm as the
best possible). The learned models cannot be told apart. A finer search over pushes would be needed to show the
residual's stage 1 lead at task level.

## Limits

- The ground truth is MuJoCo's contact model. Nothing here says how any of these models would do on real pushes.
- One object shape, one pusher, one friction pair, exact state, one network size. Friction is fixed and hidden;
  no shift in friction was tested.
- Stage 1 gives every model the rod's measured path, so arm tracking error is outside that comparison. Stage 2
  uses a path predicted with a lag model, the same for all three.
- Each network got about 3,000 gradient steps whatever the data size. The network is slightly worse at 3,000
  pushes than at 1,000 (0.83 against 0.78 mm), which suggests the budget, not the data, limits it there.
- The block is still moving slowly when its end pose is recorded (median 3 mm/s; it travels 0.32 mm more over
  the next second), and it has fewer than four table contacts on about half the steps in contact, so "resting
  on four corners" is an idealisation (reviewer's measurements).
- Stage 2: one trained model per kind (seed 0); targets are reachable by construction; one push, no replanning.

## Review

An independent reviewer recomputed this study on 13 December 2026 with separate code, including a second
implementation of the published equations (agreeing within 0.005 mm). Confirmed: all 4,500 cached pushes
regenerate exactly, the seed ranges do not overlap, both plans predate their data, all 30 trained models and both
stage 2 tables reproduce, and no model receives information from the outcome. Faults found, all corrected above:

- **The analytical model's torque-to-force ratio was wrong.** I had added the torsional term to the corner
  radius. With the elliptic friction cone this scene uses they combine as a root sum of squares:
  l = sqrt(2 x half-width^2 + (torsional coefficient / sliding coefficient)^2), 58 to 64 mm, where I had used 80
  to 89 mm. The reviewer measured the ratio directly on a block alone and it matches the corrected formula
  within about 1 mm; a sweep showed the wrong value had not been tuned to outcomes. The pilot that chose "corner"
  over "uniform pressure" compared two wrong candidates.
- **"Nothing left to learn" was not supported.** The 0.1 mm-nudge figure depends on the nudge size.
- **Loose wording.** "Halves the network's error from 300 up" was true only in translation from 1,000 up; "the
  lead does not grow as data shrinks" was true only in translation; "about 2.3 mm for everyone" left out the
  analytical model's 2.9.

Not reviewed: the pilot figures (throwaway scripts); the source papers themselves (the reviewer worked from notes).

## Next, if wanted

- A finer push search, so the planning test can separate the learned models.
- A friction shift, the one condition where a model that cannot see friction should fail.
