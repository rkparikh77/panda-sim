# Results: learned dynamics error by task phase

Run 13 December 2026 against the plan and predictions in `PLAN_contact_phase_error.md` (committed first, as
`786676c`). Re-run the same day after an independent review (see "Review" at the end); the numbers below are
from the re-run. Simulation only. Reproduce with `python -m panda_sim.learn` then `python -m panda_sim.report`.

## Headline

On this task the learned model is not where the plan expected it to be useful. A classical model with one
extra term, the arm closing on its command with the servo's own 0.1 s time constant (nothing fitted),
predicts the block as well as or better than the learned model in every phase but one over 0.2 s (in lowering
the learned model is ahead, 1.45 against 1.75 mm), and in every phase over 0.5 s, where it is much better. The contact phases (grasp, release) are the easy ones: the block barely moves, and "nothing
moves" is already within 0.2 mm at the median. The hard phase for the learned model is carrying.

So the hybrid planner as first stated, classical in free space and learned near contact, has no motivation
on this task with this gripper and these blocks. The plan named this outcome in advance.

![Block position error by phase, 0.2 s horizon](contact_phase_error_H10.png)

## Setup as run

- Data: 158,496 training transitions from seeds 0 to 139, 20,619 validation transitions from seeds 140 to 159,
  test on seeds 160 to 199. One row per 50 Hz control step for the block being handled.
- Model: MLP, 3 hidden layers of 256, one-step change in state, three training seeds (validation loss 0.066
  to 0.071 in normalised units). The learned figures below are the mean over the three seeds; in carry the
  three medians were 3.54, 3.39 and 3.49 mm, so seed spread is small next to the differences reported.
- References: nothing moves; classical with no lag (the arm reaches each command at once, a gripped block
  moves rigidly with the hand); classical with lag (the same, with a first-order lag of 0.1 s, the ratio of
  the servo's damping gain to its stiffness gain). The lag reference was added after the first results. The
  plan had named it as the next baseline if the no-lag reference failed because of lag, which it did.

## Numbers

H = 10 steps. Median (90th percentile) block position error, mm; last two columns grasp-point error

| phase | rollouts | learned | classical with lag | classical, no lag | nothing moves | learned, shifted | lag, shifted | grasp point, learned | grasp point, lag |
|---|---|---|---|---|---|---|---|---|---|
| transit | 2357 | 0.84 (2.63) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.83 (2.61) | 0.00 (0.00) | 1.33 (4.55) | 1.21 (3.23) |
| approach | 1031 | 0.52 (1.28) | 0.00 (0.07) | 0.00 (0.07) | 0.00 (0.07) | 0.52 (1.27) | 0.00 (0.07) | 0.66 (1.64) | 0.56 (2.49) |
| grasp | 600 | 0.75 (2.01) | 0.14 (1.88) | 0.18 (13.90) | 0.13 (8.11) | 0.77 (2.12) | 0.14 (1.98) | 0.49 (1.36) | 0.10 (1.81) |
| lift | 1042 | 1.42 (3.82) | 1.39 (3.33) | 10.27 (31.08) | 23.64 (59.25) | 1.42 (3.85) | 1.41 (3.31) | 0.85 (2.39) | 0.79 (3.02) |
| carry | 1942 | 3.47 (17.55) | 1.55 (3.28) | 20.21 (42.68) | 40.84 (86.37) | 3.47 (17.34) | 1.55 (3.27) | 2.17 (10.82) | 1.47 (3.38) |
| lower | 1082 | 1.45 (3.88) | 1.75 (4.49) | 6.98 (27.85) | 22.26 (56.16) | 1.43 (3.86) | 1.76 (4.44) | 0.91 (2.79) | 0.57 (2.29) |
| release | 480 | 0.49 (1.51) | 0.01 (1.52) | 0.01 (1.52) | 0.01 (1.52) | 0.49 (1.76) | 0.01 (1.52) | 0.60 (1.67) | 0.01 (1.91) |
| retreat | 846 | 0.61 (2.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.62 (1.99) | 0.00 (0.00) | 0.74 (2.24) | 0.86 (2.58) |

H = 25 steps. Median (90th percentile) block position error, mm; last two columns grasp-point error

| phase | rollouts | learned | classical with lag | classical, no lag | nothing moves | learned, shifted | lag, shifted | grasp point, learned | grasp point, lag |
|---|---|---|---|---|---|---|---|---|---|
| transit | 2357 | 2.37 (8.23) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 2.38 (8.18) | 0.00 (0.00) | 2.22 (9.48) | 1.45 (3.53) |
| approach | 1031 | 1.45 (3.66) | 0.00 (0.21) | 0.00 (0.21) | 0.00 (0.21) | 1.46 (3.71) | 0.00 (0.20) | 0.92 (2.48) | 0.14 (0.69) |
| grasp | 600 | 4.39 (13.08) | 1.60 (3.89) | 17.97 (34.16) | 27.04 (96.07) | 4.49 (13.13) | 1.62 (4.00) | 1.72 (4.66) | 1.85 (3.65) |
| lift | 1042 | 6.85 (28.49) | 1.71 (3.94) | 9.94 (34.89) | 66.59 (112.77) | 6.90 (29.63) | 1.71 (4.01) | 2.07 (7.98) | 0.80 (3.47) |
| carry | 1942 | 15.24 (82.59) | 1.98 (3.88) | 19.40 (39.70) | 99.31 (192.73) | 15.18 (81.51) | 1.97 (3.85) | 3.85 (24.70) | 1.58 (3.58) |
| lower | 1082 | 3.64 (12.61) | 2.97 (5.01) | 3.51 (12.09) | 40.23 (104.78) | 3.65 (12.83) | 3.10 (5.14) | 1.26 (4.37) | 0.20 (0.94) |
| release | 480 | 1.31 (3.85) | 0.01 (1.52) | 0.01 (1.52) | 0.01 (1.52) | 1.36 (4.38) | 0.01 (1.52) | 1.10 (3.12) | 1.90 (3.73) |
| retreat | 486 | 1.70 (6.60) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 1.70 (6.80) | 0.00 (0.00) | 1.22 (4.65) | 0.41 (1.49) |

## Predictions against results

| | Prediction | Result |
|---|---|---|
| P1 | Learned error at least 3x higher in grasp and release than in transit and carry | **Wrong, and reversed.** Grasp 0.75 mm and release 0.49 mm; transit 0.84 mm and carry 3.47 mm. Carry is the worst phase. |
| P2 | In lift and carry the no-lag classical reference is over 5 mm and the learned model under 2 mm | **Half right.** No-lag classical: 10.3 and 20.2 mm. Learned: 1.42 mm in lift, but 3.47 mm in carry. |
| P3 | In transit the references are at least as good as the learned model, which is under 0.5 mm | **Half right.** The references are exact (the block is not moving); the learned model is at 0.84 mm, not under 0.5. |
| P4 | Under shifted physics the learned error rises at least 1.5x in grasp, release and carry | **Wrong, and the test was uninformative.** Every ratio is about 1.0. Compared segment by segment, the shifted and nominal logs differ by a mean of about 0.0002 rad in joint position and 0.07 mm in block position: this randomisation barely changes the motion at all. |
| P5 | Learned grasp-point error under 2 mm in every phase | **Wrong by a little.** 2.17 mm in carry; under 1.4 mm elsewhere. |

Two of five predictions (P2, P3) held in part; none held fully.

## What the numbers say

- **The classical planner's real modelling error is servo lag, not contact.** With no lag term it is 10 to 20
  mm off after 0.2 s whenever the arm is moving; with the lag term it is 1.4 to 1.8 mm. This matches the
  collision found earlier in seed 94, where the arm was 0.06 rad behind its command at a corner.
- **The learned model compounds.** From 0.2 s to 0.5 s its carry error grows from 3.5 to 15.2 mm (90th
  percentile 83 mm), while the lag model stays at 2.0 mm (90th percentile 3.9 mm).
- **The learned model is worse than doing nothing whenever the block is at rest.** In transit, approach,
  release and retreat it adds 0.5 to 0.8 mm of drift to a block that is not moving.
- **The learned model is ahead in one place.** Lowering at 0.2 s: 1.45 against 1.75 mm. In lift the two are level
  (1.42 against 1.39 mm). At 0.5 s the lag model is ahead in lift (1.7 against 6.9 mm) and lower (3.0 against 3.6).

## Limits

- One controller's data, one model family and size, exact states, one task, a firm grasp on rigid cubes with
  compliant simulated contact. A task with sliding, pushing, toppling or deformable objects could order the
  phases differently; nothing here speaks to that.
- "Phase" is the phase at the start of a rollout. Rollouts that start late in grasp run into lift, which is
  why the no-lag reference has a 13.9 mm 90th percentile in grasp.
- Training used plain mean squared error with no reweighting of rare phases, no multi-step loss and no
  ensemble. These are standard ways to reduce compounding error and were not tried.
- The shift test did not test robustness, for the reason given under P4. A shift that matters here would
  change the servo gains, the payload or the command timing.
- Start rows are every fifth row of the whole log, not of each episode. Taking every fifth row per episode
  changes 12 rollout counts and 10 table cells, the largest from 1.52 to 1.69 mm (reviewer's measurement).
- The three scenes with no collision-free grasp (seeds 58, 142, 153 in training) contribute no rows.
- Prior art: see the section below, added when the novelty search reported.

## What this changes

1. The baseline to beat is now "classical with lag", and the planner itself should use it: its collision
   checks currently assume the arm is where it was commanded to be.
2. A learned model needs a task where the classical model is wrong for a reason other than lag. Candidates
   on this testbed: pushing a block that is not gripped, a deliberately weak grasp that slips, or stacks that
   topple.

## Prior art (novelty search, added after the results)

A targeted search (27 web searches, about 50 pages opened; most read through a summarising tool, several at
abstract level only) returned "partly done" for both parts. Nothing here should be called new without
reading these papers in full.

- **Error split by phase or contact event.** Closest: Abbas, "Predictive Sensitivity Across Contact
  Transitions in a Video World Model" (NeurIPS 2026 workshop poster, abstract only), which splits a video
  model's error at contact onset against release; Zi et al., "When Latent Linearity Helps" (same workshop,
  abstract only); Hitzler, Meier, Schaal and Asfour 2019, stage-wise error of inverse dynamics models over
  approach, grasp-lift, place and retract on a real arm (read in full; torques, not a forward model). Not
  found in this search: one study with a state-based forward model, the whole pick-and-place cycle with
  free-space phases as the reference, and a physics shift.
- **Classical in free space, learned near contact.** Closest: Seker and Kroemer (arXiv 2403.11313, read in
  full), which on a Franka selects among an analytical model, a learned outcome predictor and a simulator
  using learned estimates of model deviation; LaGrassa and Kroemer (arXiv 2206.05573) on model
  preconditions; Saleem and Likhachev (arXiv 2003.06743), cheap model in free space and simulation only for
  interactions. A reviewer would most likely call a contact-gated hybrid planner "Seker and Kroemer with a
  hand-coded precondition".

Given the results above, the second point is moot for block stacking. The first matters if the measurement
is repeated on a harder task: the per-phase table would need to be positioned against Abbas and Hitzler et al.
Full notes: `research_notes/Panda world models and residual RL/novelty_contact_phase_hybrid.md` (not committed).

## Review

An independent reviewer recomputed this study on 13 December 2026 with separate scoring code. All 80 reference
cells and 16 rollout counts of the first version matched, a retrain matched the learned columns exactly, the
splits share no scene, and the 0.1 s lag constant equals damping gain over stiffness gain on all seven joints.
The review found four faults, all corrected above:

- "As good or better in every phase" was false for lowering at 0.2 s.
- The count of predictions that held in part was stated as one; it is two.
- The shift comparison (first given as 0.007 rad and 1.6 mm) compared two logs row by row after they had fallen
  out of step. Segment by segment the difference is about 0.0002 rad and 0.07 mm.
- The logged hand position was one 2 ms physics step behind the logged joints (a fault in the environment's
  observation, now fixed and tested). Re-running moved the lag model's carry error from 1.91 to 1.55 mm and its
  lift error from 1.52 to 1.39 mm; the learned block columns did not move by more than 0.03 mm.

Not reviewed: rotation errors, the figures, the novelty search.
