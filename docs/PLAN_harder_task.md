# Plan: choosing a harder task

Written 13 December 2026, before any candidate was run. Simulation only.

## Why

On block stacking a classical model with a servo-lag term predicts the block to about 2 mm, as well as or better
than the learned model (`RESULTS_contact_phase_error.md`). A learned model only has a job on a task where the
strongest model with nothing fitted is wrong for a reason that data could correct. This plan picks that task, or
reports that none of the candidates qualifies.

## Candidates

| | Task | Strongest nothing-fitted reference | Expected before running |
|---|---|---|---|
| A | Push: the closed gripper pushes an ungripped block 10 to 15 cm across the table, with a sideways offset between finger and block centre and a random block yaw | Arm with lag; once the finger reaches the block, the block translates with the finger along the push direction and does not rotate | Passes. The block rotates and slides sideways off the finger; the reference misses both. |
| B | Weak grasp: the normal carry with grip force and friction lowered until the block sometimes slips | Arm with lag; a gripped block moves rigidly with the hand | Fails. Earlier sweeps gave 8/8 at friction 0.1 alone and at grip x0.1 alone; slip showed only in a narrow combined setting, so the outcome is likely either rigid or dropped. |
| C | Topple: a block is released with a sideways offset on the stack, so it may stay or fall | Arm with lag; a released block stays where it was released | Fails on sensitivity: near the tipping point a tiny change decides the outcome. Also needs several blocks in the model state, which the current logging does not have. |

## Tests, with thresholds fixed now

Run on pilot seeds 1000 to 1019, which no later train, validation or test split will use. Errors are block position
error in mm, 0.5 s open loop (25 control steps), over rollouts that start while the block is being moved.

1. **Reference error.** Median error of the reference at least 5 mm (2.5 times the 2 mm it reaches on stacking).
2. **Sensitivity floor.** Re-run each episode with the block's starting position moved by 0.1 mm. The median change
   in the block's final position must be under one third of the reference's median final-position error. Otherwise
   the task is too chaotic for any model to help.
3. **Shift.** Run each episode at block friction 0.5 and at 1.2. The median change in final block position must be
   over half the reference's median final-position error. Otherwise a shift study is uninformative again.
4. **Headroom at task level.** Choose the action with the reference model so that it predicts the block ends on a
   target; score a hit when the real block ends within 2 cm of it. The hit rate must be under 80%. Otherwise
   the reference is good enough for the task whatever its prediction error.

A candidate qualifies only if it passes all four. If more than one qualifies, take the one that needs the least new
code. If none qualifies, say so and stop.

## Not decided here

The learned model's design (a correction on the reference or a model from scratch; whether it sees friction and mass
or a history of states) is fixed in the study plan for the chosen task, with its own predictions, before that study
is run.
