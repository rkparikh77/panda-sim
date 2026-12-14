# Plan: several pushes to a target pose, and a shift in table friction

Written 13 December 2026, before any study seed was run and before any model was trained on the new data.
Simulation only. Pilot runs (seeds 1300 to 1429, throwaway scripts) shaped the design and are reported below.
The pilots used the analytical model and an oracle only, so the predictions about the learned models and about
the friction shift are made blind.

## Question

Stage 1 of `PLAN_push_models.md` found that a learned correction on the analytical push model predicts one push
better than a network alone, and both better than the analytical model. Stage 2 could not show that difference at
task level. Two questions here:

1. Does the difference between the three models show when a block must be brought to a target pose with several
   pushes?
2. What happens to each model when the table friction differs from the one it was built or trained for?

## What the pilots changed

- **Replanning hides model error.** The first design replanned after every push. On 30 pilot trials at a 0.5 mm
  and 0.5 degree tolerance, the analytical model ended 0.50 mm and 0.32 degrees from the target; an oracle that
  chose each push by its true simulated outcome ended 0.47 mm and 0.27 degrees away. Measuring the block after
  every push corrects the model's error, so this arm alone cannot separate the models. It is kept, with that as
  its prediction, and a **blind** arm is added: the planner never looks at the block and plans every push from
  where its own predictions say the block is. Errors add up there.
- **Small pushes.** Stage 1 pushes moved the block at least 12 mm, too coarse to finish at a target. Pushes here
  run at 0.012 to 0.12 m/s, a block travel of 0.4 to 49 mm in the pilot. The learned models are therefore
  retrained on new data with this range.
- **Turn weight.** With the stage 2 cost (0.03 m per radian) the oracle itself got stuck with the distance closed
  and the turn left over, in 5 of 15 pilot trials. With 0.1 m per radian the analytical model reached a 2 mm and
  2 degree tolerance in 30 of 30. The study uses 0.1.
- **Tolerance.** 1 mm and 1 degree: the analytical model with replanning got there in 25 of 30 pilot trials.
- **Blind collisions.** The rod is placed 5 mm clear of where the planner believes the block is. If the block is
  really in the way, the trial ends as "collided". Analytical model, blind, 30 pilot trials: 25 collided.
- **Size of the friction effect.** The same 120 pilot pushes at table friction 0.25 and 0.6 ended 1.35 mm and
  2.28 degrees, and 1.11 mm and 2.42 degrees, from where they ended at 0.4 (means). The block did not tip (largest
  tilt 0.35 degrees).

## Design

- **Trial.** Block start and target pose are drawn independently in a 12 by 20 cm area, 6 to 15 cm apart, any
  yaw. A cube looks the same every quarter turn, so turn error is taken within 45 degrees. 200 trials, seeds 90000
  on.
- **Choosing a push.** 300 random pushes (face, offset up to 0.8 of the half-width, direction within 30 degrees
  of the normal, speed 0.012 to 0.12 m/s for 0.5 s), the same draws for every model at the same step. The model
  predicts where each would leave the block; the push with the lowest cost (distance in metres plus 0.1 per
  radian of turn) is run. The rod's path is predicted from its command with the 0.1 s lag, as in stage 2. For
  speed the analytical model is integrated with 5 substeps per control step here, not 20 (3 micrometres apart
  on a test push).
- **Stopping.** Within 1 mm and 1 degree as far as the planner knows (stopped); no push predicted to help
  (stalled); rod would start inside the block (collided); arm cannot reach; or 15 pushes.
- **Arms.** Replanning: the block's pose is measured a second after every push. Blind: never measured.
- **Models.** Analytical; network; residual. Networks as in stage 1 (MLP, 3 layers of 128, about 3,000 gradient
  steps), trained on 3,000 new pushes at table friction 0.4 (episode seeds 60000 on, validation 70000 on), three
  seeds each. Every learned-model figure is the mean over the three seeds.
- **Friction shift.** The scene's table friction is 0.25 or 0.6; every model is as built for 0.4. One more model
  is reported there, **analytical, told**: the analytical model given the true friction. The residual keeps the
  0.4 analytical model it was trained on.
- **One-push prediction error** (as in stage 1, mean mm and degrees) on 1,000 new test pushes at each of 0.4,
  0.25 and 0.6 (seeds 80000, 82000, 84000 on), before the task runs.
- **Scores.** Replanning: share of trials stopped within tolerance, mean number of pushes, mean final distance
  and turn. Blind: share of trials that end without a collision, and the true distance and turn to the target
  when the trial ends, over all trials (mean and median).

## Predictions

| | Prediction |
|---|---|
| M1 | Replanning, friction 0.4: all three models stop within tolerance in at least 70% of trials and within 10 points of each other; their mean final distances are within 0.2 mm of each other. |
| M2 | Replanning, friction 0.4: mean pushes within 0.5 of each other across the three models. |
| M3 | Blind, friction 0.4: trials without a collision: analytical under 30%, network over 60%, residual over 80%. |
| M4 | Blind, friction 0.4: median final distance, residual < network < analytical, with the residual under 3 mm and the network under 5 mm. |
| S1 | One push, shifted friction: the rotation error of every model built for 0.4 at least doubles at both 0.25 and 0.6, against its error at 0.4. |
| S2 | One push, shifted friction: the analytical model told the friction has at least 30% less rotation error than the one not told, at both; it also beats the network and the residual on rotation at both. |
| S3 | One push, shifted friction: the three models built for 0.4 end within 25% of each other in rotation error; the residual's lead over the network in translation shrinks to under 20%. |
| S4 | Replanning, shifted friction: for every model the share stopped within tolerance is within 10 points of its share at 0.4, and mean pushes rise by less than 1. |
| S5 | Blind, shifted friction: the network and the residual each lose at least 20 points of collision-free trials against 0.4; the analytical model told the friction is still under 40%. |

The study answers question 1 with "yes, when the planner cannot look" if M3 and M4 hold, and "not with
replanning" if M1 and M2 hold.

## Limits known in advance

Greedy one-push lookahead, not a search over sequences. The arm is placed at the start of each push, not driven
there. One object, one pusher, exact state. Only table friction is shifted, not the rod's. The analytical and
oracle results at friction 0.4 with replanning were seen in the pilot (different seeds), so M1 and M2 are not
blind for the analytical model.
