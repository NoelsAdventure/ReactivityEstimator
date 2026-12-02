# HST Reproduction and Robot-State Conditioning Plan

Date: 2026-11-17
Status: proposed implementation plan; model training and dataset assembly have not been run.

## Objective

1. **Stage 1:** reproduce Human Scene Transformer (HST) on JRDB using the official implementation and existing perception outputs.
2. **Stage 2:** add observed robot motion as an explicit input and evaluate whether it improves pedestrian future-trajectory prediction, particularly before close interactions.

The initial Stage 2 model uses robot history and current state. Conditioning on a candidate future robot plan is an optional extension after those experiments.

## 1. Dataset and available inputs

Use **JRDB, recorded from JackRabbot**, through HST's original-paper preprocessing protocol. JRDB contains camera images, LiDAR point clouds, and sequences with stationary and moving robot viewpoints.

| Input | Available source | Preparation |
|---|---|---|
| Pedestrian positions and identities | JRDB annotated tracks, detection outputs, and downloadable test tracker results | Assemble HST's detected-position tracks with its provided scripts. |
| Pedestrian visual cues | HST's precomputed 33-keypoint 3D skeletons | Join by frame and identity; retain missing-data masks. |
| Robot trajectory and heading | HST's extracted odometry archive | Align timestamps and transform robot and pedestrians into a common frame. |
| Images | JRDB | Use for checking alignment and rendering prediction videos. |
| LiDAR clouds | JRDB | Needed if changing perception or enabling point-cloud scene context. |

**Existing outputs are sufficient to start.** Do not build a new detector, tracker, skeleton estimator, or camera–LiDAR fusion system for the reproduction.

These are associated data products rather than proof that every provided trajectory comes from a camera–LiDAR fusion tracker. HST's scripts join tracks and keypoints and compensate for robot motion.

### Downloads

- [JRDB downloads](https://jrdb.erc.monash.edu/#downloads) — account required.
- [HST data preparation instructions](https://github.com/google-research/human-scene-transformer/blob/main/human_scene_transformer/data/README.md).
- [HST keypoints archive](https://storage.googleapis.com/gresearch/human_scene_transformer/keypoints.zip) — approximately 379 MB.
- [HST odometry archive](https://storage.googleapis.com/gresearch/human_scene_transformer/odometry.zip) — approximately 1.1 MB.

Both HST archive URLs responded with HTTP 200 on 2026-11-17; their contents have not yet been downloaded or validated.

Use the tracker specified for the original-paper protocol, **ss3d_mot**, rather than silently switching to the challenge's PiFeNet tracks. Match the keypoint archive subset to the chosen tracker.

## 2. Stage 1 — Reproduce HST

### 2.1 Establish a reproducible environment

- Start with the official TensorFlow/Keras implementation.
- Pin the repository commit and resolve compatible dependency versions.
- Record Python, TensorFlow, TensorFlow Probability, CUDA, GPU model, and installed packages.
- Run model construction and one forward pass before launching preprocessing or training at scale.
- Preserve the original baseline configuration. Make extensions in separate configurations.

Code inspected for this plan:
`f60bc7fd63487f7135f70b7ed4a1f25a1f32c5bd`.

If PyTorch is needed later, establish numerical and evaluation parity after the official baseline works.

### 2.2 Assemble and inspect the data

Follow the official preparation sequence:

1. Download JRDB train/test data, required detections, the selected test tracker outputs, HST keypoints, and odometry.
2. Run `jrdb_train_detections_to_tracks.py` to associate training detections with annotated identities.
3. Run `jrdb_preprocess_train.py` and `jrdb_preprocess_test.py` using the original-paper settings.
4. Disable point-cloud processing if the selected baseline does not use scene point clouds.
5. Save an inventory of recordings, pedestrian tracks, timestamps, missing observations, and available keypoints.

Check the actual folder names against the scripts: the data README contains an `odoemtry` spelling, while the preprocessing code reads `odometry`.

Validate several recordings visually:

- A pedestrian's position and skeleton refer to the same person and frame.
- Robot and pedestrian trajectories share the same coordinate frame and units.
- A stationary person remains approximately stationary after ego-motion compensation.
- Gaps and newly appearing pedestrians stay explicitly masked.
- Missing skeletons do not remove otherwise valid position observations.

### 2.3 Match the released JRDB configuration

The checked `config/jrdb/model_params.gin` specifies:

| Setting | Released JRDB configuration |
|---|---|
| Sampling interval | Approximately 0.333 s, or 3 Hz |
| Observations | Six past samples plus the current sample: 2 s of history |
| Future horizon | Twelve future samples: 4 s |
| Total sequence | Nineteen samples |
| Agent features | Position and skeletal keypoints |
| Hidden width | 128 |
| Attention heads | Four |
| Future modes | Six |
| Scene encoder | Disabled in this configuration |

Architecture: feature encoding and combination → agent self-alignment → full self-attention → multimodality induction → further attention → trajectory-distribution prediction.

Keep the exact released masking and loss configuration. Use a checkpoint's saved operative configuration when evaluating that checkpoint; do not assume it matches every current default.

Source: [JRDB model configuration](https://github.com/google-research/human-scene-transformer/blob/main/human_scene_transformer/config/jrdb/model_params.gin).

### 2.4 Evaluate a released checkpoint first

- Restore a checkpoint with its saved configuration.
- Run the official JRDB evaluation entry point.
- Reconcile preprocessing, split, trajectory filtering, prediction masks, and metric definitions before interpreting differences.
- Treat the updated repository results as the reproduction reference; distinguish them from the original publication and challenge results.

Do not interpret “@ 1 s” metrics without inspecting whether the evaluator uses the exact horizon or averages through that horizon.

### 2.5 Train baseline models

| ID | Model | Purpose |
|---|---|---|
| CV | Constant-velocity extrapolation | Simple motion baseline |
| HST-P | HST with pedestrian positions | Establish trajectory-only performance |
| HST-PK | HST with pedestrian positions and keypoints | Main baseline for robot-conditioning comparisons |

First run a small end-to-end training job. Then train the two HST variants with three seeds, subject to measured runtime and available compute. Log completed updates and validation curves.

Use the official split for reproduction. For extension experiments, reserve development recordings from training recordings and lock the final evaluation set before tuning. Keep overlapping windows and source recordings together across splits.

### 2.6 Stage 1 outputs and completion criteria

Deliver:

- Environment specification and pinned source revision.
- Data inventory and preprocessing configuration.
- Reproduced checkpoint evaluation and retrained baseline results.
- Checkpoints, metric exports, and trajectory visualizations.
- Continuous videos showing observed history, predictions, actual future, and robot motion.

Stage 1 is complete when a released checkpoint evaluates successfully, data alignment checks pass, and any reproduction gap is quantified and explained.

## 3. Stage 2 — Explicit robot-state conditioning

### 3.1 Research question

**Does explicit observed robot motion improve pedestrian prediction relative to the same HST model using pedestrian inputs alone?**

The checked baseline loads robot position for preprocessing and pedestrian selection, but does not include a robot agent in its configured agent encoder. Explicit robot conditioning therefore changes what motion information the network can use.

### 3.2 Add one robot agent

- Reserve agent slot 0 for the robot; retain every selected pedestrian.
- Append the robot's observed trajectory to the agent-position tensor.
- Add a shared learned agent-type embedding distinguishing robot from pedestrian.
- Mask robot skeletal keypoints.
- Let the existing attention layers exchange information between robot and pedestrian tokens.
- Predict and evaluate pedestrian futures; exclude robot outputs from every prediction loss and metric.

The robot must be context even when its future is hidden. Verify its observed tokens survive all padding and attention masks.

### 3.3 Add robot features incrementally

| Experiment | Added robot information |
|---|---|
| R1 | Observed position history |
| R2 | Position history + heading + linear and angular velocity |

A proposed per-timestep state for R2 is:

`[x, y, sin(yaw), cos(yaw), vx, vy, yaw_rate]`

Compute velocity and yaw rate using past samples only, with angle unwrapping and gap handling. Fit feature normalization on training recordings only.

Encode robot state to the same hidden width as pedestrian tokens. Keep the original human visual features and multimodal output structure.

### 3.4 Coordinate and masking rules

- Use one fixed frame for each prediction window.
- Transform positions, velocity vectors, headings, and any visual geometry consistently.
- Expose only history and current observations to R1/R2.
- Keep future pedestrian positions solely as training/evaluation targets.
- Keep future robot measurements hidden from the history-conditioned model.
- Select online-visible pedestrians and interaction subsets using information available at prediction time.

The existing loader includes selection calculations over the extracted window. Audit these explicitly. Preserve the official protocol for Stage 1; if introducing past-only selection for Stage 2, rerun the unconditioned baseline with that same selection rule.

### 3.5 Training and controlled comparison

| Model | Pedestrian inputs | Explicit robot inputs |
|---|---|---|
| HST-PK | Position + keypoints | None |
| HST-PK + R1 | Same | Position history |
| HST-PK + R2 | Same | Full observed state |

- Initialize robot-conditioned variants from the same Stage 1 checkpoint for matched fine-tuning comparisons.
- Give the baseline the same additional training budget.
- Record newly initialized parameters and checkpoint-loading differences.
- Keep recording splits, pedestrian windows, future modes, losses, and evaluation code matched.
- Report three-seed results.
- Add a shuffled-robot-history diagnostic if useful: a benefit that survives incorrect robot context warrants checking for confounds.

### 3.6 Evaluate prediction quality and timing

Report:

- minADE and minFDE at the same number of modes.
- Most-likely-mode ADE/FDE.
- NLL and predictive interval coverage.
- Inference latency.
- Results for all pedestrians, moving-robot sequences, and nearby interaction cases.

Define interaction groups in advance from observed relative distance, closing speed, and projected encounter geometry. Include stationary-robot cases to see when conditioning is useful.

For the late-estimation concern, evaluate forecasts issued **before closest approach or passing**, not only forecasts issued after avoidance becomes obvious. Future ground truth may identify timing for retrospective analysis, but must never enter the model input or online selection.

Render matched continuous videos with stable IDs, robot path, pedestrian observations, predicted modes and probabilities, and synchronized error plots.

Stage 2 succeeds if robot conditioning improves held-out prediction consistently, with evidence of improvement before close encounters. Improvement remains an experimental question.

## 4. Optional extension — Condition on a future robot plan

Robot history supplies context. A candidate robot plan supplies intended future motion.

The repository contains `CBPIsHiddenGenerator`, which exposes agent 0's future while hiding other agents' futures. Its docstring mentions a `robot_as_0th_agent` setting, but that parameter was not found in the checked model configuration. Implement and verify the robot packing; do not assume a configuration flag completes it.

If pursued:

1. Supply a candidate robot path while masking pedestrian futures.
2. Train and evaluate this separately from history-only conditioning.
3. Distinguish an oracle recorded robot future from a deployable planner-generated candidate.
4. Audit training–deployment mismatch and test different candidate plans for the same observed scene.
5. Treat sensitivity to candidate paths as learned conditional behavior, not proof of causal human response.

Closed-loop navigation and intervention learning are subsequent tasks.

## 5. Implementation map

| Existing location | Planned work |
|---|---|
| `data/README.md` and preprocessing scripts | Data assembly and provenance |
| `jrdb/input_fn.py` | Robot agent packing, shared windows, selection audit |
| `model/agent_feature_encoder.py` | Robot-state encoder |
| `model/agent_encoder.py` | Agent-type embedding and robot feature handling |
| `model/preprocess.py` | Context visibility, missing features, pedestrian-only prediction mask |
| `is_hidden_generators.py` | History-only masks; optional conditional-plan masks |
| `losses.py` and `metrics/` | Confirm exclusion of robot targets throughout |
| New experiment configurations | Baseline, R1, R2, and optional plan conditioning |
| New visualization script | Continuous matched prediction videos |
| New evaluation script | Recording-level summaries and encounter-timing analysis |

Paths are relative to `human_scene_transformer/`. These are proposed edits, not completed files.

## 6. Verification before full training

- Changing hidden future human values does not change predictions.
- In R1/R2, changing hidden future robot values does not change predictions.
- Changing observed robot history can affect pedestrian predictions.
- Robot targets contribute zero to loss and evaluation metrics.
- Adding a robot does not drop a pedestrian because of an agent-count cap.
- Position-only observations remain usable without keypoints.
- Derivative features do not cross gaps or use future observations.
- Checkpoint restoration reports expected new and missing parameters.
- Stage 2 baseline and conditioned models use identical pedestrian examples.

## Sources

- [HST project and paper](https://human-scene-transformer.github.io/)
- [Official implementation](https://github.com/google-research/human-scene-transformer)
- [JRDB dataset description](https://jrdb.erc.monash.edu/dataset/)
- [JRDB data configuration](https://github.com/google-research/human-scene-transformer/blob/main/human_scene_transformer/config/jrdb/dataset_params.gin)
- [Feature encoding implementation](https://github.com/google-research/human-scene-transformer/blob/main/human_scene_transformer/model/agent_encoder.py)
- [Prediction masks](https://github.com/google-research/human-scene-transformer/blob/main/human_scene_transformer/is_hidden_generators.py)

