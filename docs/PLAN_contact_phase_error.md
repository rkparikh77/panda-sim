# Plan: where does a learned dynamics model go wrong during stacking?

Written 13 December 2026, before any data was logged or any model trained. Simulation only.

## Objective

Measure the open-loop prediction error of a small learned dynamics model on the Panda stacking task,
separately for each phase of the task, on held-out scenes and under shifted physics. This is the first two
weeks of a larger aim: a hybrid planner that keeps the classical planner in free space and consults a
learned model only near contact. The measurement decides whether that planner is worth building.

## Research questions

1. In which phases is the learned model's error largest, and by how much?
2. In which phases does the learned model predict the block better than the assumption the classical
   planner already makes (the arm follows its command exactly; a gripped block moves rigidly with the hand;
   an ungripped block stays still)?
3. Which phases degrade most when mass, friction, gripper stiffness and joint damping are shifted?

## Method

- **Data.** Rollouts of the classical baseline, one sample per 50 Hz control step, for the block being
  handled. Train on seeds 0 to 139, validate on 140 to 159, test on 160 to 199, all with nominal physics.
  Shift test: seeds 160 to 199 with `--randomize`. No test seed is used for any choice.
- **Phases**, as the controller labels them: transit (to the block), approach, grasp (gripper closing), lift,
  carry, lower, release (gripper opening), retreat. Finger-block and block-support contact flags are logged
  as well, so results can be re-cut by contact events.
- **State.** Arm joint positions and velocities, gripper width, block position relative to the grasp point,
  block rotation, block linear and angular velocity, block half-size, and the gap between the block's
  underside and whatever is beneath it. Action: joint target minus joint position, and the gripper command.
- **Model.** An MLP (3 hidden layers of 256) predicting the one-step change in state, trained with mean
  squared error on normalised targets. Three training seeds. Grasp-point kinematics are computed exactly
  from the predicted joints, not learned.
- **Evaluation.** Open-loop rollouts of 10 steps (0.2 s, primary) and 25 steps (0.5 s) started from every
  fifth step of each test episode, fed the actions the controller actually sent. Reported per phase at the
  start of the rollout: block position error (mm) and rotation error (degrees) at the end of the horizon,
  and grasp-point position error (mm). Medians and 90th percentiles, with the spread over training seeds.
- **References.** (a) Persistence: nothing changes. (b) The classical assumption described in question 2,
  using the commanded joint targets.

## Predictions (committed before running)

- **P1.** The learned model's median 10-step block position error is at least 3 times higher in grasp and in
  release than in transit and in carry.
- **P2.** The classical assumption is worse than the learned model in carry and lift, with a median 10-step
  block error of at least 5 mm against under 2 mm for the learned model, because the arm lags its command.
- **P3.** In transit, persistence and the classical assumption are at least as good as the learned model for
  the block (which is not moving), and the learned model's median error there is under 0.5 mm.
- **P4.** Under shifted physics, the learned model's block error rises by at least 1.5 times in grasp,
  release and carry, and by less than 1.5 times in transit and approach.
- **P5.** The learned model's median 10-step grasp-point error is under 2 mm in every phase.

## What each outcome means

- If the learned model does not beat the classical assumption in grasp, lower and release, the hybrid
  planner as stated has no motivation on this task, and that is reported as the result.
- If the classical assumption fails mainly because of servo lag (P2), the honest comparison for a planner is
  a classical model with a lag term, and that becomes the next baseline before anything learned.
- Failed predictions are reported next to the ones that held.

## Known limits, stated in advance

- The data come from one controller, so the model sees only the states that controller visits; nothing here
  says how it behaves on other policies.
- States are exact simulator states, with no sensing noise.
- The phases come from one task and one gripper. Contact here is a compliant simulated contact; Parmar,
  Halm and Posa (arXiv 2103.15406) report that learned models degrade as contact gets stiffer.
- One model family and size. A different architecture could order the phases differently.
- Prior art: the literature review did not find a per-phase error measurement on an arm task. A targeted
  novelty search is running; its verdict will be appended here and no novelty is claimed until then.

Added after the run: the novelty search returned "partly done" for both the measurement and the hybrid
planner. Details and the closest papers are in `RESULTS_contact_phase_error.md`.
