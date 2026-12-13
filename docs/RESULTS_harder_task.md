# Results: choosing a harder task

Run 13 December 2026 against the criteria in `PLAN_harder_task.md` (committed first, as `83acac4`). Simulation
only. Pilot seeds 1000 to 1019, 20 episodes per candidate. The probe scripts were throwaway and are not in the repo.

## Headline

None of the three candidates qualifies. On rigid cubes with exact state, a model with nothing fitted is within
about 2.5 mm over 0.5 s in all three, and good enough for the task in all three. By the plan's own rule, the search
stops here: there is no harder task on this testbed, as built, that gives a learned dynamics model a job.

## Numbers

Block position error in mm. A candidate needs all four tests.

| Test | Threshold | A push | B weak grasp (friction 0.5, grip x0.5, mass 0.16 kg) | C topple |
|---|---|---|---|---|
| 1. Reference error, 0.5 s, median | at least 5 | **2.47** (p90 6.50), fail | **2.29** (p90 4.49), fail | **2.52**, fail |
| 2. Change from a 0.1 mm nudge, median | under 1/3 of final reference error | 1.48 against 8.21 / 3 = 2.74, pass | 0.01, not scored | 0.10 against 0.84, pass |
| 3. Change from friction 0.5 to 1.2, median | over 1/2 of final reference error | 3.33 against 4.10, fail | 1.66, not scored | 0.00, fail |
| 4. Hit rate with the reference choosing the action | under 80% | 100%, fail | 85% stacked, fail | 85%, fail |

- **A, push.** 150 to 160 mm pushes with the closed gripper, sideways offset up to 0.8 of the block's half-width,
  random yaw and direction. The reference (arm with lag; block translates with the finger) ends a median 8.2 mm
  from the real block after the whole push, and never more than 20 mm.
- **B, weak grasp.** Four settings. The two mild ones behave rigidly: reference error 2.1 to 2.3 mm, 85% and 100%
  stacked. The two strong ones (friction and grip at 0.2 and 0.15 of nominal) never lift the block at all, 0 of 20
  stacked, and the simulation went numerically unstable in many episodes. No setting in between was found where
  the block slips part of the way. Tests 2 and 3 are "not scored" because the final-position reference error was
  not computed for B; it had already failed tests 1 and 4.
- **C, topple.** The upper block dropped 2 mm onto the lower with a sideways offset of 0.5 to 1.3 half-widths, no arm.
  It stayed in 17 of 20 and fell in the 3 with the largest offsets that put its centre past the edge (0.99, 1.14,
  1.23; one at 0.98 stayed). "Falls when the centre of mass is past the edge" predicts every outcome, and friction
  changed nothing.

## Predictions against results

| | Predicted | Result |
|---|---|---|
| A | Passes | **Wrong.** Fails three of four. |
| B | Fails: either rigid or dropped | **Right.** |
| C | Fails on sensitivity | **Right that it fails, wrong about why.** It is not sensitive (0.1 mm); it fails because a simple rule already predicts it. |

## Seen but outside the criteria

In the push the block turned by a median of 14.7 degrees (up to 34), and the reference predicts no rotation. The
criteria above were fixed on position only, so this does not rescue candidate A. It does say where the simple
reference is wrong. Two cautions before building on it: the standard analytical push model (the quasi-static
limit-surface model) does predict rotation and was not run here, and pushing is the most studied case of analytical
against learned models (Kloss, Schaal and Bohg, arXiv 1710.04102; Fazeli, Ajay and Rodriguez, arXiv 2009.03994;
both known here at abstract level only). Also, 5 of 20 pushes moved the final block position by more than 3 mm
after a 0.1 mm nudge (up to 13.7 mm), so part of that rotation is not predictable by any model.

## Limits

- 20 pilot episodes per candidate, one speed (0.1 m/s push), one block shape, one pusher.
- Candidate B's search over settings was four points, not a sweep.
- Test 4 for B and C used the task's own success (stacked; did not fall) as the hit.

## What this leaves

1. ~~Put the lag term in the planner.~~ Tried the same day and not kept. Transits swept through their waypoints
   whenever the arm's lag-predicted path (first-order lag, 0.1 s) was collision-free, and stopped at each waypoint
   otherwise. On seeds 0 to 199: 197/200 and 0 collisions, the same as before, so the prediction was safe. But
   the gain was 1.8% fewer control steps (1,157 to 1,136 per episode; 81 of 197 episodes changed), against a
   predicted 10 to 20%, and the peak acceleration went from 0.79 to 1.72 times the limit, because a path of straight
   segments has a velocity jump at each corner. Stopping at each waypoint already handles lag and costs little.
   Making a sweep legal would need blended corners, which the 1.8% does not justify.
2. A learned model would need something this testbed does not have: objects that are not rigid cubes (round, tall,
   articulated or deformable), or state that is not given exactly (camera input). Either is a new build, and camera
   input was named as out of scope at the start.
3. Push to a target pose, scored on orientation, with the limit-surface model as the reference. Possible, but it
   would be a reproduction of known work, not a gap.

## Review

An independent reviewer re-ran the probe scripts on 13 December 2026: the push numbers and the weak-grasp and
topple numbers reproduced exactly, and the transit trial's step counts (1,156.8 to 1,136.3, 81 of 197 changed)
were recomputed. The verdict "none qualifies" stands. Four measurements did not match their definitions:

- **Topple, test 1.** 2.0 of the 2.52 mm is the probe's own 2 mm drop onto the lower block; without it the
  figure is 0.60 mm. Still a fail.
- **Topple and weak grasp, test 4.** 17 of 20 is too few to place against an 80% threshold (95% interval 62 to
  97%). On 200 fresh seeds the topple hit rate is 71.5%, which would pass test 4. Topple still fails tests 1
  and 3.
- **Push, test 4.** The probe took the reference's own prediction as the target; it did not search for an action
  to reach a target set in advance, as the plan describes.
- **Weak grasp, shift.** Run at 0.5 and 1.2 times the already weakened friction, not at 0.5 and 1.2.

Not re-run: the transit trial's collision count and acceleration peak (the code was reverted).
