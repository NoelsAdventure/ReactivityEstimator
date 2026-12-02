# Multi-Transmotion: Trajectory Prediction Before Behavior Classification

## Objective

Implement and evaluate **Multi-Transmotion as a pretrained trajectory predictor on our SNS or SCAND data**, before using its features for behavior classification.

- Official repository: https://github.com/vita-epfl/multi-transmotion
- Paper: https://arxiv.org/abs/2411.02673

**First complete trajectory prediction and report the results. Leave classifier implementation for the next stage.** Work within the existing project and preserve our current HST/STARS pipelines.

## 1. Inspect the model and available data

Inspect the official implementation, pretrained checkpoints, and our existing dataset processing code. Verify:

- Which checkpoints are available: general pretrained versus dataset-specific fine-tuned weights.
- Architecture, input shapes, preprocessing, masking, and prediction heads.
- Observation duration, prediction duration, and supported frame rates.
- Coordinate conventions and how predictions are converted back into metric coordinates.

The released pretraining configuration uses 128-D tokens, a six-layer multimodal Transformer, and a four-layer social Transformer. **Verify these against the checkpoint actually loaded.** Report missing or unexpected checkpoint keys; do not silently evaluate randomly initialized layers.

For SNS and SCAND, inventory:

- Available metric pedestrian trajectories and robot odometry.
- Track duration, timestamps, sampling rate, gaps, and identity consistency.
- Available images, skeletons, and their coordinate conventions.
- Existing recording-level splits and preprocessing artifacts.

Produce a compact inventory and select the dataset with the most reliable trajectories and sufficient future observations. Account for known SCAND camera/LiDAR alignment and tracking issues; do not assume existing tracks are ground truth.

**Important:** our SNS classification windows are approximately 2.5 seconds long. They cannot directly support two seconds of observation plus four seconds of future evaluation. Check whether longer source tracks are available. If needed, use longer SNS source recordings or SCAND tracks. Do not extrapolate trajectories to manufacture ground truth.

## 2. Build a trajectory-only dataset adapter

Start with **pedestrian trajectories only**, using the model's official missing-modality handling.

- Use a fixed world/odometry frame so robot movement does not appear as pedestrian movement.
- Match the official target-centered preprocessing.
- Include neighboring pedestrians using only information available during observation.
- Resample using timestamps and document interpolation limits.
- Exclude unreliable tracks and windows crossing large gaps or identity switches.
- Keep observation and future data strictly separated, including preprocessing and feature construction.
- Do not add the robot as a pedestrian token without verifying compatibility; keep this as a separate future experiment.

Prefer the checkpoint's native observation and prediction settings. If the available data requires shorter horizons, verify implementation support and clearly document the changed protocol.

Split by **recording before creating overlapping windows**. Reuse an existing recording-grouped split where appropriate. Do not randomly divide neighboring windows across train and test. Fit any dataset-dependent normalization using training recordings only.

Inspect sample overlays before running the full evaluation.

## 3. Evaluate the frozen pretrained predictor

Run inference without updating model weights. Compare against:

1. **Constant-velocity prediction**, estimated from the observation history.
2. **Our existing HST predictor**, if compatible weights and inputs are available.

Use identical test windows, observation histories, and prediction horizons.

| Measurement | Purpose |
| --- | --- |
| ADE and FDE in meters | Overall and endpoint prediction error |
| Displacement error at 1, 2, 3, and 4 seconds, where supported | Error growth with forecast horizon |
| Ground-truth travel distance at each horizon | Context for interpreting errors |
| Number of windows, tracks, and recordings | Evaluation coverage |
| Inference latency and hardware | Deployment feasibility |

Report both path distance traveled and net displacement over the forecast horizon. Show their distributions or quantiles, rather than only a mean. Avoid normalizing errors by near-zero displacement for stationary pedestrians.

Inspect how the model produces multiple trajectory hypotheses. Report **minADE/minFDE with the hypothesis count explicitly stated**, and explain how the hypotheses are selected. Do not present a ground-truth-selected best trajectory as a deployable single prediction. If the model provides no probabilities or ranking, state that limitation. Match hypothesis counts when comparing multimodal predictors and distinguish oracle metrics from single-prediction metrics.

Show representative successes and failures, including straight walking, turns, crossing interactions, and stopping. Overlay observed trajectories, ground truth, predictions, and robot motion. Use explicit time horizons and meter-scaled axes.

## 4. Add skeletal inputs after trajectory-only inference works

Audit our existing pose extractor before connecting it to the model:

- Map joint names and anatomical definitions to the unified 39-joint layout.
- Verify units, axes, origin, scale, and temporal normalization.
- Check whether poses are camera-relative or body-relative and reproduce the expected convention.
- Mask unsupported or unreliable joints using the official mechanism.
- Do not treat padded zeros as valid joint measurements.
- Verify how the original pipeline handles BlazePose output; sharing an extractor family does not establish identical preprocessing.

Compare **trajectory-only versus trajectory plus pose on exactly the same eligible windows**. Report pose availability separately so differences in test coverage do not explain the results.

## 5. Diagnose performance before classification

Summarize:

- Does frozen pretraining outperform constant velocity, and at which horizons?
- How does it compare with HST?
- Do pose inputs improve prediction?
- Are failures caused by tracking, coordinate conversion, pose mismatch, or model transfer?

If frozen performance is weak after preprocessing is verified, run a clearly separated **trajectory fine-tuning experiment**, using training recordings only and selecting checkpoints on validation recordings. Keep zero-shot and fine-tuned results separate.

Good forecasting would support further investigation, but **would not by itself prove that its features distinguish behavior labels**. Poor forecasting should prompt diagnosis rather than automatically ruling out useful classification features.

## 6. Prepare the subsequent classifier experiment

After completing the prediction report, propose the feature extraction interface:

- Extract target-person features after the social Transformer.
- Specify which tokens to select or pool into a fixed-size vector.
- Verify that features require observed inputs only, with no future ground-truth leakage.
- Compare frozen features against limited fine-tuning.
- Include explicit robot-relative context for person-to-robot labels.
- Evaluate against our HST/STARS classifier using the same recording-level splits.
- Plan macro-F1, per-class precision/recall, and a confusion matrix because SNS behavior labels are imbalanced.

Do not implement this stage yet.

## Deliverables

Provide:

- Reproducible dataset conversion and evaluation commands.
- Saved configurations, split manifests, and checkpoint provenance.
- Metric tables and trajectory visualizations.
- A short report identifying data limitations and recommending whether to proceed to classification.

Continue through routine implementation decisions autonomously. If a required checkpoint or usable trajectory source is unavailable, report the exact missing dependency and complete all independent work first. Do not fabricate benchmark results or label tracked estimates as manually verified ground truth.
