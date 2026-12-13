# Results: learned dynamics error by task phase

Run 13 December 2026 against the plan and predictions in `PLAN_contact_phase_error.md` (committed first, as
`786676c`). Simulation only. Reproduce with `python -m panda_sim.learn` then `python -m panda_sim.report`.

## Headline

On this task the learned model is not where the plan expected it to be useful. A classical model with one
extra term, the arm closing on its command with the servo's own 0.1 s time constant (nothing fitted),
predicts the block as well as or better than the learned model in every phase, and much better over the
longer horizon. The contact phases (grasp, release) are the easy ones: the block barely moves, and "nothing
moves" is already within 0.2 mm at the median. The hard phase for the learned model is carrying.

So the hybrid planner as first stated, classical in free space and learned near contact, has no motivation
on this task with this gripper and these blocks. The plan named this outcome in advance.

![Block position error by phase, 0.2 s horizon](contact_phase_error_H10.png)

## Setup as run

- Data: 158,496 training transitions from seeds 0 to 139, 20,619 validation transitions from seeds 140 to 159,
  test on seeds 160 to 199. One row per 50 Hz control step for the block being handled.
- Model: MLP, 3 hidden layers of 256, one-step change in state, three training seeds (validation loss 0.066
  to 0.071 in normalised units). The learned figures below are the mean over the three seeds; in carry the
  three medians were 3.51, 3.41 and 3.48 mm, so seed spread is small next to the differences reported.
- References: nothing moves; classical with no lag (the arm reaches each command at once, a gripped block
  moves rigidly with the hand); classical with lag (the same, with a first-order lag of 0.1 s, the ratio of
  the servo's damping gain to its stiffness gain). The lag reference was added after the first results. The
  plan had named it as the next baseline if the no-lag reference failed because of lag, which it did.

## Numbers

H = 10 steps. Median (90th percentile) block position error, mm; last two columns grasp-point error

| phase | rollouts | learned | classical with lag | classical, no lag | nothing moves | learned, shifted | lag, shifted | grasp point, learned | grasp point, lag |
|---|---|---|---|---|---|---|---|---|---|
| transit | 2357 | 0.84 (2.65) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.83 (2.62) | 0.00 (0.00) | 1.45 (4.56) | 1.54 (4.06) |
| approach | 1031 | 0.51 (1.27) | 0.00 (0.07) | 0.00 (0.07) | 0.00 (0.07) | 0.52 (1.27) | 0.00 (0.07) | 0.74 (1.72) | 0.62 (3.08) |
| grasp | 600 | 0.75 (2.01) | 0.15 (1.88) | 0.18 (13.90) | 0.13 (8.11) | 0.78 (2.13) | 0.15 (1.98) | 0.51 (1.45) | 0.10 (2.08) |
| lift | 1042 | 1.43 (3.81) | 1.52 (3.43) | 10.52 (31.25) | 23.64 (59.25) | 1.43 (3.85) | 1.60 (3.41) | 0.92 (2.44) | 0.85 (3.66) |
| carry | 1942 | 3.47 (17.59) | 1.91 (3.84) | 20.60 (43.36) | 40.84 (86.37) | 3.48 (17.34) | 1.90 (3.89) | 2.27 (10.71) | 1.86 (4.23) |
| lower | 1082 | 1.45 (3.88) | 1.97 (4.47) | 7.38 (28.25) | 22.26 (56.16) | 1.44 (3.88) | 1.97 (4.44) | 0.98 (2.80) | 0.62 (2.85) |
| release | 480 | 0.48 (1.51) | 0.01 (1.52) | 0.01 (1.52) | 0.01 (1.52) | 0.49 (1.76) | 0.01 (1.52) | 0.62 (1.71) | 0.01 (2.22) |
| retreat | 846 | 0.61 (1.99) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.62 (1.99) | 0.00 (0.00) | 0.79 (2.28) | 0.94 (3.15) |

H = 25 steps. Median (90th percentile) block position error, mm; last two columns grasp-point error

| phase | rollouts | learned | classical with lag | classical, no lag | nothing moves | learned, shifted | lag, shifted | grasp point, learned | grasp point, lag |
|---|---|---|---|---|---|---|---|---|---|
| transit | 2357 | 2.37 (8.23) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 2.37 (8.20) | 0.00 (0.00) | 2.32 (9.43) | 1.83 (4.31) |
| approach | 1031 | 1.46 (3.69) | 0.00 (0.21) | 0.00 (0.21) | 0.00 (0.21) | 1.47 (3.71) | 0.00 (0.20) | 0.96 (2.47) | 0.13 (0.76) |
| grasp | 600 | 4.42 (12.97) | 1.60 (3.89) | 17.97 (34.16) | 27.04 (96.07) | 4.48 (13.05) | 1.62 (4.00) | 1.87 (4.94) | 2.25 (4.30) |
| lift | 1042 | 6.85 (28.70) | 1.82 (4.06) | 10.14 (35.09) | 66.59 (112.77) | 6.92 (29.75) | 1.84 (4.13) | 2.11 (8.05) | 0.97 (4.18) |
| carry | 1942 | 15.27 (82.25) | 2.23 (4.08) | 19.49 (39.96) | 99.31 (192.73) | 15.23 (81.71) | 2.23 (4.09) | 3.88 (24.75) | 1.97 (4.42) |
| lower | 1082 | 3.62 (12.68) | 2.88 (4.79) | 3.48 (12.10) | 40.23 (104.78) | 3.65 (12.90) | 2.97 (4.91) | 1.27 (4.40) | 0.20 (1.17) |
| release | 480 | 1.30 (3.83) | 0.01 (1.52) | 0.01 (1.52) | 0.01 (1.52) | 1.36 (4.36) | 0.01 (1.52) | 1.16 (3.25) | 2.34 (4.44) |
| retreat | 486 | 1.71 (6.61) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 1.69 (6.73) | 0.00 (0.00) | 1.24 (4.64) | 0.44 (1.87) |

## Predictions against results

| | Prediction | Result |
|---|---|---|
| P1 | Learned error at least 3x higher in grasp and release than in transit and carry | **Wrong, and reversed.** Grasp 0.75 mm and release 0.48 mm; transit 0.84 mm and carry 3.47 mm. Carry is the worst phase. |
| P2 | In lift and carry the no-lag classical reference is over 5 mm and the learned model under 2 mm | **Half right.** No-lag classical: 10.5 and 20.6 mm. Learned: 1.43 mm in lift, but 3.47 mm in carry. |
| P3 | In transit the references are at least as good as the learned model, which is under 0.5 mm | **Half right.** The references are exact (the block is not moving); the learned model is at 0.84 mm, not under 0.5. |
| P4 | Under shifted physics the learned error rises at least 1.5x in grasp, release and carry | **Wrong, and the test was uninformative.** Every ratio is about 1.0. The shifted and nominal logs differ by a mean of 0.007 rad in joint position and 1.6 mm in block position: this randomisation barely changes what the model predicts. |
| P5 | Learned grasp-point error under 2 mm in every phase | **Wrong by a little.** 2.27 mm in carry; under 1.5 mm elsewhere. |

One of five predictions held in part; none held fully.

## What the numbers say

- **The classical planner's real modelling error is servo lag, not contact.** With no lag term it is 10 to 20
  mm off after 0.2 s whenever the arm is moving; with the lag term it is about 2 mm. This matches the
  collision found earlier in seed 94, where the arm was 0.06 rad behind its command at a corner.
- **The learned model compounds.** From 0.2 s to 0.5 s its carry error grows from 3.5 to 15.3 mm (90th
  percentile 82 mm), while the lag model stays at 2.2 mm (90th percentile 4.1 mm).
- **The learned model is worse than doing nothing whenever the block is at rest.** In transit, approach,
  release and retreat it adds 0.5 to 0.8 mm of drift to a block that is not moving.
- **Where the learned model is ahead, the margin is small.** Lift and lower at 0.2 s: 1.43 against 1.52 mm and
  1.45 against 1.97 mm. At 0.5 s the lag model is ahead in lift (1.8 against 6.9 mm) and lower (2.9 against 3.6).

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
- No independent reviewer has recomputed these numbers yet.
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
