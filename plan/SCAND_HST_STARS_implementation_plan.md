# SCAND + HST Latent Learning + STARS Comparison

Implementation plan for Claude — 29 October 2026 — revision 5, retaining Claude's Stage 1 implementation and ordering the Stage 2 dataset/modality comparisons

## Objective and agreed scope

Build an estimator of a person's action relative to a robot using motion history and visual cues. Use STARS's released labeled examples, recover their corresponding SCAND images, and learn a latent representation with an HST-based encoder before training a small classifier. Compare this architecture with STARS, first on its released task and then on person → robot labels relevant to our navigation framework.

Implement exactly these three stages:

1. Prepare and clean an aligned dataset containing visual cues, trajectories, and existing labels.
2. Learn an HST-based latent representation and classify STARS's released labels; compare against STARS.
3. Train both architectures on person → robot labels and evaluate their usefulness for our framework.

**Fixed method decision:** combine HST's human observation backbone with STARS's latent-learning objective and frozen, low-label classifier. This is an intentional hybrid, not an unchanged reproduction of HST forecasting. Preserve HST's feature-specific encoders, learned feature fusion, agent self-alignment, and full attention over human agents and observed time. Replace the forecasting suffix with STARS-style per-entity Gaussian latents and relational reconstruction; do not substitute HST's forecasting loss for the requested representation-learning recipe.

**Robot-context decision, explicitly requested by the user:** human features remain masked individually when unavailable. Robot motion history replaces scene information as the source for HST-style context cross-attention. Humans remain the agent set; the robot is a separate context branch, not a human with a fabricated skeleton. Derive a robot latent from that branch and human latents after robot-context attention. Scene occupancy/point-cloud encoders are excluded from the primary model; LiDAR may still support metric person tracking and alignment.

**Latest user decision — retain Claude's Stage 1 implementation:** the user has reviewed Claude's videos, finds the dataset promising, and accepts the current extraction choices for now. Continue using the existing implementation, outputs, checkpoints, thresholds, tracking, pose, head/face gating and cached auxiliary cues. Do not rebuild Stage 1 to reproduce HST preprocessing exactly, replace its extractors, remove YuNet gating, or change its head formula merely to follow the earlier revision's preferred choices. Document what it actually does and add only the interfaces needed to consume its outputs in Stage 2. This decision supersedes contrary Stage 1 extraction instructions and extra pilot prerequisites in revision 3. HST's backbone/masking plus robot context and STARS's latent-learning/frozen-classifier design remain unchanged.

**Latest Stage 2 experiment decision:** first retrain STARS and ours using only the released STARS trajectories; next retrain both using only our new LiDAR + camera trajectories for the same labeled windows; finally add visual cues to ours on those new trajectories. This is an ordered comparison within Stage 2, not three new project stages. STARS remains motion-only throughout the five primary runs. Keep the labels, identities, windows and recording-grouped split fixed; measure the effect of missing visuals rather than requiring greater visual coverage before beginning motion-only training. See §2.0 for the run matrix and comparison rules.

**Evidence boundary:** original HST modules, STARS's objective, and our task/context adapters must be identified separately in a source map. This document specifies work to implement; it does not establish that the user's Stage 1 or Stage 2 code already implements it. The requested benefit is fewer action labels for a given held-out classification performance, to be tested rather than assumed.

**Label decision:** reuse released STARS labels in Stage 2. Their unresolved automatic-label generator is not a prerequisite for building Stages 1–2. Preserve provenance and distinguish the released target from any verified directional interpretation. Stage 3 requires a separate source of person → robot training labels; implement that interface without inventing missing annotations.

**Sparsity decision:** limited action supervision motivates learning representations from unlabeled training observations. Missing tracks/keypoints are a separate problem handled through observation masks, confidence, and missing-modality training. A latent representation does not create additional independent observations.

## Three review perspectives and decisions — revision 3

The planner, skeptical reviewer, and decision-maker reviewed the existing plan and the upstream code separately. Their agreement is a design review, not experimental evidence. All three stages and the intended HST + STARS hybrid are retained; this revision edits Stages 1–2 and their supporting instructions. Stage 3 text is preserved. The subsequent user decision accepting Claude's Stage 1 pipeline takes precedence over the original review recommendations about replacing extraction choices.

| Perspective | Material finding | Binding revision |
| --- | --- | --- |
| Planner | Robot-level odometry alignment and a one-frame pose overlay do not establish label–person–image correspondence; reported 20-row durations are not necessarily 2.5 seconds. | Preserve physical clocks and source observation identities, and finish person/label links needed by training. The latest user decision retains Claude's existing pipeline without requiring an additional pilot before continuation. |
| Skeptical reviewer | HST's paper and released code disagree on head direction; whole-feature masking differs from joint masking; forecasting defaults and cross-framework caching can silently invalidate the hybrid. | Pin and document both head conventions, actual mask behavior, observed-window overrides, one differentiable pretraining graph, and module-level source correspondence. |
| Decision-maker | The method should remain HST encoding + STARS Gaussian relational pretraining. Robot context is a deliberate replacement for scene context, and visual inputs might be ignored by a motion-only reconstruction target. | Specify the exact human/context branches and real latent bottleneck; keep a small matched experiment set and one named masked-reconstruction extension if justified. |

### Source evidence and explicit adaptations

H1 denotes the supplied HST paper; S1 denotes the supplied STARS paper. Paper page references below are inherited from the previous audit. Code-level findings in this revision were checked at the commits recorded under References. A published method description and its released implementation must not be silently treated as identical.

| Evidence | Consequence for this project |
| --- | --- |
| H1 §III-A describes 33 estimated 3D keypoints and head direction from ear midpoint toward eye midpoint. Pinned HST jrdb/input_fn.py instead computes yaw from keypoint 8 minus keypoint 7, rotated by pi/2. | Document Claude's actual head convention and gating. Keep both HST formulas as references, without requiring a new extraction pass or formula change. An ears-based method is not categorically unlike released HST; YuNet gating is an accepted implementation difference for now. |
| HST data/utils.py rotates keypoints into odometry axes without translating them; its translation augmentation leaves keypoints unchanged. MediaPipe WorldLandmarks have an estimated hip-centered origin. | Keep root-relative articulation separate from metric person location. Validate axes, scale and transforms; do not call rotated hip-relative coordinates calibrated absolute scene joints. |
| HST AgentKeypointsEncoder consumes a flattened 99-value skeleton, and PreprocessLayer invalidates an entire feature if any scalar is NaN. | Store joint-level masks, but explicitly adapt them to whole-skeleton validity for the primary upstream-compatible encoder. A partial-joint encoder is a separate extension. |
| HST AgentSelfAlignmentLayer uses temporal learned-query attention plus the original token residual; it is not hard-coded to future tokens. Model/preprocess defaults otherwise apply forecasting masks. | Retain the actual layer on observed event-window tokens. Set the event-window configuration and explicit hidden mask; pool only after the backbone. Do not fabricate future tokens or replace self-alignment with pooling. |
| Pinned JRDB model_params.gin has width 128, four heads, two full-attention blocks before mode induction, and no enabled scene encoder. HST also provides a nonmultimodal scene-context cross-attention block. | Keep the exact pre-mode human backbone. Deliberately enable a masked robot-context version of HST's context block; replacing its source and adding robot key masks are project adapters, not claims about the default JRDB model. |
| HST's feature-fusion attention uses key_dim=hidden_size per head; self-alignment uses hidden_size/num_heads. Its context block hardcodes no K/V mask. | Reuse TensorFlow modules first. Ports need numerical, mask and parameter mapping. The robot-history context adapter must add validity masking and finite all-missing handling. |
| S1 §§3.4–3.5 / Appendix C.2 specify per-node Gaussian latents, pair-conditioned reconstruction and a frozen robot-plus-person linear classifier. | Retain this objective and probe recipe. The HST backbone, robot-only context encoder, temporal readout and integration with the STARS bottleneck are explicit adaptations. |
| S1 Appendix C.4 describes label-statistics adaptive sampling despite an unsupervised reconstruction loss. | Use label-independent sampling in the controlled experiment and count pretraining/probe/validation/tuning label access separately. Preserve the native sampler only in release_reference. |
| H1 reports missing poses and stronger visual benefits for limited history; its results concern trajectory prediction rather than action classification. | Measure SCAND feature coverage and short-history classification. Visual-use diagnostics and held-out label-efficiency curves are required before claiming benefit. No improvement is assumed. |

### Priority and decision rules

- **Required first for motion-only runs:** traceable released label–trajectory identities, a shared timing/coordinate contract, a recording-disjoint controlled manifest, exact HST human modules and robot-context mask adapter, and shared STARS reconstruction targets and frozen probes. Image links and visual calibration are needed only when enabling the corresponding sensor-derived inputs; missing visual cues must not block the released-trajectory baseline.
- **Ordered primary sequence:** Stage 2A: STARS and hybrid on released STARS motion; Stage 2B: both on our new LiDAR + camera motion; Stage 2C: hybrid on that same new motion plus skeletons. These are five primary runs. STARS receives no skeleton/head/visual stream in this sequence; limit claims about architectural visual integration accordingly.
- **Required diagnostics:** unavailable human features retain the person's motion; missing robot context is handled explicitly; reconstruction gradients reach both branches; visual removal/shuffling and a retrained motion-only control test whether vision survives pretraining.
- **Defer:** new scene encoders, separate gaze networks, body-yaw inputs, broad extra-data collection, multiple auxiliary losses, full forecasting/GMM training, and complete seed/budget sweeps for every optional variant.
- **If full-motion reconstruction ignores vision:** report the primary result, then permit one predeclared masked-motion variant with matched corruption and removal of every derived-target shortcut. Do not search many losses on the test set.
- Failed alignment, missing features and negative visual results are outcomes to report. They do not justify guessed correspondences, fabricated inputs, or removal of difficult classes from the main evaluation.

## Instructions to the implementing agent

- Inspect the target repository and its AGENTS.md instructions before editing. Reuse existing modules and environments when suitable; the layout and CLI names below are proposed interfaces, not claims that these files already exist.
- Pin upstream commits and record dependency versions, dataset checksums, feature-extractor checkpoints, configuration, and random seeds.
- Implement a small end-to-end pilot before bulk extraction or long training. Download only the SCAND recordings needed by the selected episodes, with resumable caching.
- Continue independently through routine implementation choices. When an external dependency is missing, record the precise blocker, continue independent work, and never fabricate data or results.
- Keep raw downloads and original labels immutable. Write cleaned datasets and corrected alignments as versioned derivatives with a change log.
- Use training data for normalization, representation learning, and fitting; validation for selection/calibration; test only for final evaluation. For aligned_controlled, enforce recording-level separation for all such operations; release_reference preserves the upstream split with overlap disclosed. Preserve original recording IDs. Test image/identity integrity may be checked, but do not select alignment thresholds, extractors, or model settings using test action scores.
- Maintain separate protocol names for official-release reproduction and verified/aligned evaluation. Do not silently repair an artifact and compare the resulting score directly with a published score from another protocol.

## References and known starting evidence

Primary sources:

- **S1:** the supplied *STARS: From Spatiotemporal Dynamics to Social Representations in Human-Robot Interaction* PDF; exact file SHA-256 `3642e40bdde4a47ba46c8ac24a4cb82c81ea822e9ec9542a9b51b3ca7bf1cc1f`.
- **H1:** the supplied Salzmann et al. (2023), *Robots That Can See: Leveraging Human Pose for Trajectory Prediction* PDF; exact file SHA-256 `56f1a3653363e38e011824429c60ba091c88404ada0275863f7b1eac286003d0`.
- STARS code and downloads: https://github.com/ut-amrl/stars
- STARS project: https://larg.github.io/stars/
- HST code: https://github.com/google-research/human-scene-transformer
- HST source pin for this revision: f60bc7fd63487f7135f70b7ed4a1f25a1f32c5bd. Inspect human_scene_transformer/model/{agent_encoder,agent_feature_encoder,agent_self_alignment,attention,preprocess,model}.py, config/jrdb/model_params.gin, jrdb/input_fn.py, and data/utils.py at this commit.
- HST exact source tree: https://github.com/google-research/human-scene-transformer/tree/f60bc7fd63487f7135f70b7ed4a1f25a1f32c5bd
- MediaPipe coordinate and execution contracts: https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker/python
- HST paper/project, *Robots That Can See: Leveraging Human Pose for Trajectory Prediction*: https://human-scene-transformer.github.io/
- SCAND project: https://www.cs.utexas.edu/~xiao/SCAND/SCAND.html
- SCAND paper: https://www.cs.utexas.edu/~xiao/papers/scand.pdf
- Official SCAND data: https://doi.org/10.18738/T8/0PRYRH
- SCAND mirror: https://huggingface.co/datasets/franciszzj/SCAND
- Original bag-number metadata: https://github.com/HareshKarnan/SCAND_Dataset_Download/blob/master/download_links.csv
- SNS data: https://huggingface.co/datasets/michaelmunje/SocialNav-SUB
- SNS code: https://github.com/LARG/SocialNavSUB
- SNS paper: https://arxiv.org/html/2509.08757v1

The following observations were verified against downloaded files. Recompute them against the exact versions used by the implementation, rather than treating this document as a replacement for an audit.

| Item | Verified release observation |
| --- | --- |
| STARS repository inspected | Commit `13d840c5c0677ff52e928eea1679ba5ce1f19c14` |
| SNS repository inspected | Commit `1eb7a98bf330eac217b3de7371c9b3f87d8a02b1` |
| STARS SNS train / validation | 2,369 / 683 episodes; 191 / 34 source sequence IDs |
| Pedestrian–episode targets | 11,185 train; 4,046 validation |
| Original training JSONs | All 3,052 have 20 trajectory rows, indices 0–19, and `interpolated: true`; robot starts at `(0,0,0)` |
| Legacy combined HDF5 | `combined_v1.h5`: 6,021 graphs, comprising 2,969 SEAN-T and 3,052 SNS graphs; temporal edge features have 40 steps |
| Legacy SNS evaluation HDF5 | `social_nav_eval_combined.h5`: 60 graphs, 25 sequence IDs, 372 pedestrian targets; `raw_timesteps=10`, stored edge features have 40 steps |
| Original SNS human collection | 60 clips, 10 front-view JPEGs per clip, 399 pedestrian–clip instances; these are not necessarily 399 unique people |
| Robot coverage in inspected STARS SNS files | All 225 train/validation and 25 evaluation sequence IDs contain `Spot`; this is not all of SCAND |

Released hard-label counts, in a fixed order that must be explicit in code:

| Split | avoid | follow | overtake | yield | not_consider |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 1,044 | 803 | 37 | 19 | 9,282 |
| Validation | 376 | 311 | 14 | 5 | 3,340 |
| Legacy evaluation HDF5 | 43 | 29 | 0 | 6 | 294 |

Do not confuse the old combined format with the native v3 heterogeneous pipeline. Relevant STARS files include `download_data.sh`, `src/dataloaders/socialnav_to_hdf5_v3.py`, `src/dataloaders/socialnav_to_hdf5_eval.py`, `src/train_unified_gnn_vae_v3.py`, `src/train_snsb_linear_probe_v3.py`, and `src/eval_label_efficiency.py`. The v3 oracle loader interpolates input to the checkpoint's SNS timestep count, normally 20; the old combined converter stores 40 steps.

The original SCAND release supplies sensor recordings and robot state/control, not annotated human skeletons, head poses, eye gaze, or ground-truth human tracks. Skeleton and head-orientation outputs in this project must be identified as estimates.

## Stage 1 — Prepare and clean the aligned dataset

### 1.1 Inventory sources and establish label provenance

Audit original STARS JSONs, HDF5 files, split indices, and selected SCAND recordings; retain checksums and numeric sample indices. Build a target-to-source mapping with episode/person IDs, not lexicographic `sample_0`, `sample_1`, etc. order. Preserve original releases and create separate reproduction and audited views.

Preserve hard targets and probability vectors separately. Investigate the reported 44 train and 5 validation non-one-hot targets; do not silently replace the released hard-label training with soft-label training. Keep these fields distinct:

| Field | Meaning |
| --- | --- |
| `stars_released_action` | Unmodified released target; directional interpretation verified or unresolved |
| `robot_to_person_action` | Verified robot-actor target, e.g. SNS `q_robot_action_pN` |
| `person_to_robot_action` | Verified person-actor target, e.g. SNS `q_person_action_pN` |

Record source/question, class order, vote distribution, tie policy, hard-target derivation, and label version. Human-node attachment does not establish the actor. Unresolved automatic-label provenance does not block the released-label comparison.

Reproduce the reported legacy evaluation inconsistency: 25 of 60 stored scene IDs disagree with clips suggested by vote-vector collections; `sample_35` reportedly stores `56_Spot_0` while matching votes from `101_Spot_1_155`. Coincident votes cannot prove image/person identity. Recover correspondence through original IDs/metadata and independent sensor evidence; quarantine unresolved label–trajectory pairs. Do not infer the published experiment's correctness from one legacy artifact.

**Earlier reported handoff, not a fresh implementation audit:** recording 67 has a robot/odometry match and a reported 5.03 s duration for 20 rows; SNS recording 101 has ten pixel-matched JPEGs; BlazePose ran on one frame. The handoff also reports 16 original recordings shared by train/validation. The user subsequently reviewed newer videos and accepted the existing implementation as the working baseline. Determine current completion from its actual artifacts; do not treat this earlier handoff as a claim that no further work has occurred.

### 1.2 Recover recording, segment, timestamps, and person correspondence

Treat `67_Spot_0_200` as a recording/segment/start-index candidate, not a raw frame number or timestamp. `_0` need not begin at bag time zero. Inventory topics and timestamps for the recordings actually required; full-SCAND downloading is not a pilot prerequisite.

Initial anchors are training episode `67_Spot_0_200` (people `78`, `80`; candidate `A_Spot_Union_Union_Wed_Nov_10_67.bag`) and SNS clip `101_Spot_1_155` (candidate `B_Spot_LBJ_Thompson_Sat_Nov_13_101.bag`). Resolve bag paths against the selected source manifest.

1. Discover RGB, LiDAR/depth, odometry, calibration, and TF topics. Record message/header clocks, offsets, dropped frames, and clock-conversion evidence.
2. Match SNS JPEG sequences within candidate bags; verify pixels or documented image conversions, monotonic timestamps, and robot motion. `traj_data.pkl` is a robot-pose anchor, not an existing timestamp map.
3. For training windows without images, match released relative robot trajectories to odometry using constrained timing and coordinate transforms. Report the best and competing subsequences. Straight/stationary motion requires an independent anchor; low residual alone is insufficient.
4. Associate every released target person across the whole recovered window using original tracking mappings when available, otherwise temporal continuity plus compatible projection/range geometry. Inspect crossings and competing people. A robot-level alignment or one-frame overlay is insufficient.
5. Export per-row correspondence, residuals, evidence, review status, and unresolved alternatives. Separate unknown timestamps from known timestamps whose RGB/person association failed.

Continue Claude's current alignment and extraction workflow. A second independent training-recording check is a useful later spot check, not a new prerequisite imposed on the accepted implementation. Keep existing settings/versioning and never tune alignment using final test action scores.

Preserve processed row indices, recovered physical times, RGB message times, time residuals, and unique source-observation IDs. Twenty interpolated trajectory rows do not establish twenty images, 8 Hz, or 2.5 s; the 67 handoff reports 5.03 s. Ten SNS JPEGs are ten source observations. Reusing one image for several model rows retains its source ID and never increases independent visual-observation counts. Store observed/interpolated/unknown trajectory provenance; an episode-wide `interpolated: true` cannot identify originally observed rows.

Produce timestamped full-window overlays with released IDs, visual IDs, trajectories, boxes, pose/head estimates, and association confidence. Failed image association masks the visual stream while preserving independently verified motion/labels. Failed label–trajectory identity excludes that target from cleaned supervised evaluation. Report exclusions and missingness by split/class, without selecting easy visual positives.

### 1.3 Retain Claude's visual extraction pipeline

Use Claude's existing implementation as the Stage 1 baseline. The user has reviewed its videos and accepts its current feature quality and implementation differences. Pin the code/configuration and extractor versions so the dataset feeding Stage 2 is reproducible; do not replace this pipeline for paper conformity.

| Cue | Accepted current implementation |
| --- | --- |
| Person boxes/image tracks | YOLO12m + ByteTrack |
| Skeleton | MediaPipe BlazePose heavy, 33 points, with its existing crop-size rule |
| Face visibility | YuNet with its existing threshold and validity handling |
| Head yaw | Existing ears-based calculation, including its current face-detection gate |
| Body yaw | Existing shoulder/hip-derived estimate, retained as a cached auxiliary cue |

These entries describe the reported implementation, not a new source-code audit. Read the actual code to record its formula, output fields, confidence/masks, crop transforms, coordinate axes, units and temporal state. Do not replace its outputs based solely on the table. Preserve its current data and videos; avoid a new extraction pass unless a concrete downstream incompatibility requires one.

Expose a thin dataset adapter for Stage 2. Preserve the existing 33-point outputs, confidence, source frame/person IDs, robot/person trajectories and any available validity flags. Identify whether pose coordinates are normalized image landmarks, estimated hip-relative WorldLandmarks, or another stored representation. Apply required formatting/normalization or known coordinate conversions in the adapter and name them explicitly. Never silently relabel normalized coordinates as metric 3D or hip-relative offsets as absolute person locations. This documentation/interface work does not require changing the extractor.

Head direction remains an estimate rather than measured eye gaze. HST's pinned code uses an ear-vector yaw plus pi/2; its paper describes eye midpoint minus ear midpoint. Keep this discrepancy as a source note, and label Claude's actual convention accurately. No formula swap, extra head model, alternate head cache or removal of YuNet gating is required for this baseline.

Keep cached face and body-yaw cues. Their availability does not automatically add new input streams to the Stage 2 primary M+S model; head/extra-cue experiments can consume the existing outputs later. Missing visual estimates must leave valid motion/labels usable. Reuse existing masks when present; add an adapter-level missing-feature mask where needed for HST, without inventing confident observations or silently rewriting the extraction policy. Raw joint confidence can remain available even when HST's 99-value input uses a whole-feature mask.

Record any calibration/axis assumptions already used. Prefer the current working transforms and report their conventions; add a conversion only where Stage 2 needs one. Camera-frame cues must be identified as such. Preserve crop-to-full-image mapping and source timestamps so features remain associated with the correct person/window.

Keep the existing image/video processing mode. If it is stateful, verify state is not accidentally shared between different people's crops; fix an observed identity/state bug rather than replacing the method categorically. Where practical, expose the same implementation through recorded-data and live-input adapters. Record future-dependent smoothing separately for the eventual causal application.

The immediate priority is to make the current dataset consumable by Stage 2: consistent tensor shapes, masks, timestamps, label/person correspondence and training-only normalization. Broader quality audits and new extractor comparisons are optional follow-ups, not reasons to restart the accepted Stage 1 work.

### 1.4 Canonical schema, cleaning, and splits

Use architecture-independent Parquet/JSONL manifests and versioned numerical feature arrays, with HST/STARS adapters. Include:

- Episode/source keys, checksums, protocol/split, recording/segment, camera/calibration IDs, physical timing and timing-status fields.
- Released and visual person IDs, correspondence/evidence, person motion/headings, the existing skeleton/head/body/face outputs with their actual coordinate conventions, confidence, masks, provenance, and label references.
- **Separate robot history/context:** timestamped robot positions/headings, available derived motion and validity. Robot motion supplies the requested context instead of a scene encoder; no human skeleton is fabricated for the robot.
- Separate masks/reasons for absent RGB, unresolved timing/identity, failed extraction, invalid pose/head, interpolation, padding, and artificial corruption; source-observation IDs remain traceable.

Check finite values, lengths/order, duplicate observations, ID switches, impossible transforms, angle wrapping, class counts, and support lost to cleaning. Fit normalization on training data only.

`release_reference` preserves upstream splits and reports shared recordings. `aligned_controlled` keeps every window of a recording together, with a frozen recording-disjoint train/development/test manifest. Reproduce the reported 16-recording overlap audit; do not claim recording isolation for the original split. Grouping governs representation learning as well as classifier fitting.

Store actual physical deltas for new inputs; preserve STARS's original per-step edge convention in reproduction. A model-grid adapter must declare resampling and elapsed-time handling. Causal exports use only observations already received; future-dependent smoothing and gap filling remain explicitly offline.

### 1.5 Outputs and acceptance gates

Deliver `dataset_inventory.json`, `episodes.parquet`, `person_frame_alignment.parquet`, `labels.jsonl`, calibration and split manifests, a versioned feature store, `dataset_schema.md`, `alignment_audit.md`, coverage reports, and pilot overlays. Provide one deterministic, resumable build command with configuration/checkpoint hashes.

Stage 1 accepts visual training only when:

1. The accepted implementation's selected windows have sufficient timing/person correspondence to attach the intended labels; reuse its current pilot evidence and add checks only where a concrete mapping remains unresolved.
2. Each included target has verified label–trajectory identity and either a verified image/person link or an explicit missing-visual mask.
3. Physical intervals, repeated source observations, existing feature conventions and the Stage 2 mask/shape adapter are documented; no alternate extractor/head convention is required.
4. Counts/missingness/exclusions and both split protocols are reproducible; test labels did not select extractor/alignment settings.
5. The current build/cache workflow and dataset adapter reproduce the selected full windows; an online wrapper may follow without replacing the accepted extraction pipeline.

Motion-only implementation can progress independently. Poor visual coverage is a measured limitation, not permission to invent features or report the bulk pipeline complete.

## Stage 2 — HST architecture with STARS latent learning and limited-label classification

### 2.0 Run the dataset and modality comparisons in the user's order

Preserve the three overall project stages. Complete the following comparisons inside Stage 2, using the same HST + robot-context architecture, STARS-style Gaussian pretraining and frozen linear-probe recipe. Here `M_release` means the unmodified released numerical human/robot trajectories and trajectory headings; `M_new` means our new sensor-derived trajectories matched to those same labeled people/windows; `S` means the accepted 33-point skeleton stream with its validity masks.

| Order | Run ID | Architecture | Motion source | Visual input | Main question |
| --- | --- | --- | --- | --- | --- |
| 2A | `stars_release_m` | Retrained STARS | `M_release` | None | Released-trajectory reference |
| 2A | `hybrid_release_m` | Ours: HST + robot context + STARS latent learning | `M_release` | None | Does the encoder change help on the same released motion? |
| 2B | `stars_new_m` | Retrained STARS | `M_new` | None | What changes when STARS uses our new trajectories? |
| 2B | `hybrid_new_m` | Ours | `M_new` | None | What changes when ours uses our new trajectories? |
| 2C | `hybrid_new_ms` | Ours | The same `M_new` as 2B | `S`, masked when unavailable | Do visual cues help ours beyond the same motion-only input? |

**2A comes first.** Use the released STARS motion values, including trajectory heading and robot odometry, without replacing human positions with our detections. No raw camera images, LiDAR-derived person positions, skeletons, head direction, face cues or body yaw enter either model. Cached visual fields may remain in the store but must be disabled/masked in this run. Train the full encoder/bottleneck/decoder, freeze the encoder, and fit/evaluate the same linear classifier. This run does not wait for new person-to-camera links or better visual coverage.

**2B changes the trajectory source for both models.** Use our LiDAR + camera trajectory product from the accepted Stage 1 pipeline. This remains numerical motion-only input: neither raw images/point clouds nor skeleton/head/body features enter the encoders. Record whether the product is fused or associated tracks, its units, heading derivation, confidence and source observations; do not claim fusion that the implementation does not perform. Preserve the original person ID, label and event window through a documented mapping. Both models receive the same retained observations, robot-path version, physical time grid and trajectory information. Missing or unresolved new-track identity is not filled with a nearby person's trajectory.

**2C changes only visual availability for ours.** Keep the 2B trajectories, targets, people/windows and split fixed, and enable existing trusted skeletons with the HST masks. Retain valid motion-only people when their skeleton is unavailable. Compare `hybrid_new_ms` directly with `hybrid_new_m`; do not silently restrict the multimodal model to visible people. Keep Claude's accepted extraction/gating implementation. Head/face/body additions remain separately named follow-ups; the first visual comparison is `M_new+S`.

Retrain each of the five encoders on its declared inputs; do not reuse a released combined-data checkpoint or merely swap trajectory sources at inference and call that retraining. Reuse architecture settings, matched objectives, decoder/probe capacity, latent size, label-independent sampling and paired seeds/budget subsets. Fit preprocessing on the appropriate training trajectory version only, and share its numerical scales across the two architectures within that version. A smaller initial probe-budget screen may precede the full label-efficiency curve.

Keep the frozen recording-grouped train/development/test manifest identical across 2A–2C. Report 2A on all eligible released targets. For an old-versus-new trajectory comparison, also evaluate the saved released-trajectory models on the exact eligible new-trajectory target intersection; report exclusions and counts. Report 2B and 2C on the same targets, with a fixed visual-available subset as an additional diagnostic. If the new source removes training instances, add released-motion controls retrained on that same training intersection before attributing a difference to trajectory quality alone. Do not compare old-full with new-filtered scores as a pure sensor effect.

For every run, derive reconstruction inputs and targets consistently from that run's trajectory version using the same relative-pose/delta convention. Reconstructing released trajectories from new inputs is a separate denoising task and is not the primary 2B/2C objective. Keep action labels unchanged even when trajectory estimates change; document any label/trajectory conflicts without generating replacement labels. Pretraining does not use the action targets.

### 2.1 Lock the hybrid architecture and its source mapping

The primary method deliberately combines HST's human-observation backbone with STARS's Gaussian relational reconstruction and frozen-probe recipe. It does **not** train HST's original trajectory-forecasting objective. Its hypothesis is lower action-label demand, not an already established improvement over STARS. Preserve all three project stages.

Pin HST to commit `f60bc7fd63487f7135f70b7ed4a1f25a1f32c5bd`. Record the STARS reference commit, feature-extractor checkpoint, and complete configuration. Before training, write `source_map.md` mapping every reused upstream module to its local implementation and marking every adapter. Do not describe an invented or simplified Transformer as HST.

**Robot context replaces scene context**, following the user's architecture decision. Human agents retain their own masked feature streams. The robot supplies a separate temporal context; it is not an additional human agent, and it has no skeleton stream. Do not add a point-cloud/occupancy scene encoder to the primary method. Raw LiDAR can still support person localization and association in Stage 1.

Implement this exact primary contract, with batch `B`, humans `N`, human-window steps `T`, robot-context steps `Lr`, and hidden width `D=128`:

1. **Human backbone:** feature-specific HST encoders → `FeatureAttnAgentEncoderLearnedLayer` → unchanged `AgentSelfAlignmentLayer` → the two full agent–time self-attention blocks preceding `multimodality_induction` in the pinned JRDB configuration. Preserve residuals, normalization, positional features, feature attention, and masks. Use four heads, hidden/feature width 128, feed-forward width 128, and dropout 0.1 as the starting configuration. Stages 2A/2B supply matched motion `M` only; Stage 2C enables the 99-value 33×3 skeleton `S` in addition. Disable/mask skeletons throughout both pretraining and probing for motion-only runs.
2. **Robot context:** robot motion and any matched robot goal/context channels → separate instances of HST-compatible feature/time encoders and learned feature fusion on a singleton robot axis → robot tokens `[B,Lr,128]`. Use the position encoder, circular heading encoder, and shared-time convention; add a goal encoder only when the matched information contract requires it. No additional robot temporal Transformer is part of the primary specification. This encoder receives no human features. Keep feature validity and units explicit. This is a new context adapter, not an unchanged HST scene encoder.
3. **Context fusion:** humans `[B,N,T,128]` query the robot tokens as K/V through `RobotContextCrossAttn`, based on HST's `SceneNonMultimodalCrossAttnTransformerLayer`. Add a valid-robot-key attention mask; upstream `attention_mask=None` is insufficient. Broadcast robot context across human queries without mixing batch items. Use `Lr=T` on the same measured grid for the primary implementation. For a sample with no valid robot keys, bypass the entire context block and preserve its incoming human tokens; do not let an all-masked softmax or layer biases fabricate robot context. Padded human queries remain invalid. Preserve the layer's documented residual/normalization/feed-forward behavior when context is available and test both cases explicitly.
4. **Gaussian readouts:** new masked temporal mean pooling after context fusion summarizes each human over valid observed-position timesteps. Separate mean and log-variance linear heads output `muHuman` and `logvarHuman`, each `[B,N,128]`; their weights and readout rule are shared across humans, never person-specific. Mean-pool valid robot context tokens and use separate robot heads for `muRobot`/`logvarRobot`, each `[B,128]`. Use explicit latent-validity flags and guarded pooling: no valid endpoint history means no valid latent, not an observed zero agent. Exclude unavailable endpoint pairs from reconstruction and return an unavailable prediction for a robot–person probe requiring that endpoint. Record pooling masks and parameter counts. Pooling is a readout **after** HST; it must not replace feature attention, self-alignment, or full self-attention.
5. **STARS decoder/probe:** reconstruct each retained directed relation from its endpoint latents; the action probe consumes robot plus target-human posterior means. Neither module receives raw features through a skip connection.

Cut the upstream forecasting suffix **before** `multimodality_induction`. Remove mode induction, subsequent mode-dependent forecasting blocks, and the GMM prediction head together. Do not reinterpret a mode axis as an ordinary time or agent axis. This is an explicitly documented HST-backbone adaptation, not full unchanged HST.

For an observed event window set `num_steps=T`, `num_history_steps=T-1`, and explicitly supply an all-false `is_hidden` mask in the unmasked primary run. Natural missingness remains represented separately. Self-alignment operates over visible time tokens for each human and remains in the model without dummy future tokens or future targets. Its residual retains timestep-specific information. For the masked-reconstruction variant, supply the artificial hiding mask explicitly.

Use one differentiable training graph. The initial route is TensorFlow HST plus TensorFlow Gaussian heads, robot-context adapter, and STARS-equivalent decoder/loss. Validate the decoder and loss numerically against a small PyTorch STARS reference before training. A feature-cache boundary between trainable HST and a PyTorch decoder would stop reconstruction gradients and is not allowed. Latent caching is permitted only after the encoder is frozen. A PyTorch HST port requires module-level numerical, mask, and parameter-count parity; a generic pre-existing “HST-style” module is not an exemption. In particular, preserve upstream attention dimensions: feature cross-attention uses `key_dim=128` per head, whereas four-head agent self-alignment uses `key_dim=32` per head. Do not silently standardize these values.

This context design is asymmetric: robot latents summarize robot history alone; human latents are conditioned on humans and robot context. Native STARS can make its robot latent interaction-conditioned through message passing. Disclose this difference. Human latents carrying robot information is expected conditioning, not a bottleneck bypass. Do not detach robot K/V by default; reconstruction gradients must reach both context and latent paths.

### 2.2 Define observation, timing, and feature contracts

Use the canonical store and exact supplied person/target mapping. Expose explicit motion-source (`released_stars` or `scand_lidar_camera`) and modality (`motion_only` or `motion_skeleton`) settings, and assert they match the §2.0 run ID. Keep the source arrays immutable. The released-motion adapter can be used before visual or new-trajectory alignment is complete. Keep variable-agent batching and explicit robot/human types. Never use persistent pedestrian IDs, scene names, or recording IDs as predictive embeddings. Retain each target and use the same documented neighborhood if memory requires a cap; do not silently impose HST's dataset-specific agent limit.

Provide matched position and trajectory-heading information to both architectures. Trajectory heading is distinct from estimated head direction. If the STARS reference receives a robot goal or another context channel, either supply the same information to the hybrid's robot encoder or remove it from the controlled STARS inputs and name that protocol change. Match available information, neighborhood, normalization, and source observations; the adapters may encode that information differently.

Use actual elapsed seconds and one shared time origin. Do not import JRDB's 3 Hz spacing into SCAND windows. For irregular sampling or variable-duration windows, add an explicit timestamp adapter that supplies measured elapsed time to HST's sinusoidal/time embedding path rather than treating index as physical time. Mark it as a new adapter and expose the same timing information to the controlled STARS input. A fixed-grid alternative is acceptable only when its measured sampling interval and resampling rule are documented. Keep native STARS per-step edge deltas in exact release reproduction; distinguish them from physical velocities.

The primary skeleton stream formats Claude's existing 33-point outputs into HST's 99-value input with an explicit whole-feature availability mask. Record actual coordinates and adapter conversions rather than claiming an unchanged HST extraction pipeline. Preserve available per-joint confidence/validity; do not insert valid zeros for missing joints. Additional per-joint encoding remains a separate extension. Missing pose/head must not remove an otherwise valid motion track.

Primary vision uses `M+S`; do not automatically add head, face and body-yaw streams to that run. Head-only/extra-cue follow-ups consume Claude's existing estimates and validity, including its current YuNet gate. Record the actual formula and its relationship to the differing HST paper/code definitions; no re-extraction or convention swap is required. Head orientation remains an estimate rather than measured eye gaze or proof of awareness.

Keep natural motion/pose/head masks, human padding, robot K/V validity, and artificial `is_hidden` separate. Construct validity from the store's masks before numerical zero-sanitization. When reusing upstream `PreprocessLayer`, encode unavailable raw features with NaNs so it records `has_data` correctly and then sanitizes them internally; pre-filling zeros before that step would mark missing features as observed. NaNs must not reach feature linear/attention layers. All-missing feature branches and robot context must remain finite. Encoder attention may span the complete observed event window. For any deployment-oriented replay, both robot and human inputs must end at the same prediction cutoff and must not depend on later smoothing, association, or gap filling.

### 2.3 Pretrain STARS-style Gaussian relational representations

Each node has a 128D diagonal Gaussian posterior. Reparameterize during pretraining; use posterior means for deterministic probing. For valid directed relations, optimize STARS-equivalent temporal edge reconstruction plus KL against `N(0,I)`:

`L = sum_relation lambda_relation * masked_MSE(e_ij, D(z_i,z_j,relation_type)) + beta * KL`.

Match STARS's target channels, direction, temporal ordering, normalization, per-relation reduction, valid-element weighting, KL aggregation, and beta schedule. Robot–human, human–robot and human–human relations must not be collapsed into an undirected target. Fixed relation-type embeddings and learned decoder time-slot queries are allowed. Raw robot context, goals, motion, skeleton, relative edges, input-dependent transform metadata or source IDs must not bypass into decoder/probe. Trainable robot-context information reaches these outputs only through the Gaussian latents.

First run a tiny deterministic-bottleneck reconstruction smoke test to check optimization, masks and gradients. Then enable Gaussian sampling and the pinned/matched KL recipe. This smoke test is engineering validation, not a scientific result. Log per-relation/channel reconstruction, human/robot KL, posterior variance, and turn/short-history diagnostics. Robot latents may be partly redundant with robot-conditioned human latents; measure this without requiring a particular ablation outcome as a correctness test.

Controlled pretraining uses the same training observations for both encoders within each trajectory version, an action-free manifest, and uniform label-independent sampling. Follow §2.0: released STARS motion first, new LiDAR + camera motion second, then new motion plus skeletons for ours only. Fit normalizers on training data only. No validation/test recording enters controlled optimization. Native STARS combined SEAN-T/SNS training and its action-label-statistics sampler belong to a separate `release_reference` run. Its nominal probe-label fraction must not be represented as a strict total-label budget. Our new dataset here is a sensor-derived trajectory/feature version of the same labeled windows, not authorization to add unmatched recordings. Additional unlabeled SCAND recordings are deferred and require matched data access for both architectures.

**Check whether pretraining retains useful vision in 2C.** Verify gradients reach the visual encoder and changing valid visual values can change latents. These are path checks, not evidence of social semantics. Compare separately trained `hybrid_new_m` and `hybrid_new_ms` on the same development targets and new trajectories. Also remove or shuffle visual values while retaining the same masks; distinguish this perturbation diagnostic from a retrained motion baseline. A low reconstruction loss or separated visualization alone does not demonstrate a visual benefit. Keep visual diagnostics out of the earlier motion-only model-selection runs.

If full-motion reconstruction ignores vision or gives no validation benefit, report that result. Permit one predeclared masked-motion reconstruction variant, applied consistently to both controlled architectures. Hide portions of previously observed training motion, retaining valid original values only as targets. Recompute/mask every dependent input—relative edges, neighboring deltas/velocities, pooled summaries, robot context and coordinate anchors where affected—so the hidden target cannot re-enter through another channel. Do not invent targets for naturally unobserved poses or trajectories. Match masking rates, loss scales and selection budgets. No default skeleton/head reconstruction losses, conditional prior, or stack of auxiliary objectives is authorized for the first comparison.

### 2.4 Freeze the encoder and fit the action classifier

Use `stars_released_action` and its fixed class order. Do not regenerate labels or infer direction from a human-node attachment. Call a target robot → person only where provenance verifies that direction. Stage 2 evaluates released-window labels; Stage 3 retains its separate person → robot dependency.

Freeze HST, robot context, pooling, posterior heads, and normalization state. Train only `Linear(256,5)` on `concat(muRobot,muTargetHuman)`—1,285 parameters including bias. The decoder is discarded for inference. Verify frozen weights and normalization statistics remain unchanged after probe training. Cache latents only from the frozen model in inference mode, with checkpoint/configuration hashes.

Use identical saved labeled-instance subsets for every model. Record selected probe-label counts, validation-label counts, tuning access and any pretraining-label access separately. In strict budget experiments, unselected labels cannot determine sampling, class weights, stratification, hard-example mining or subset selection. Derive such quantities from selected labels or disclose the additional access and call the result probe-label efficiency. Preserve rare-class support and missing classes in reports rather than silently modifying the task.

### 2.5 Run bounded comparisons and evaluate the correct claims

Use three protocols: `release_reference` for pinned upstream reproduction; `aligned_controlled` for traceable label–motion instances with recording-disjoint splits; and Stage 3's existing `causal_person_robot` protocol. `aligned_controlled` includes people without visual cues through explicit masks; visual-link acceptance is not the motion-only eligibility rule. Use it for all five ordered §2.0 runs. The release protocol may preserve original recording overlap; report it. Never compare a repaired/aligned subset's score directly with a published release score as though the task were unchanged.

The primary experiment matrix is exactly the five runs in §2.0. First compare `stars_release_m` with `hybrid_release_m`; then `stars_new_m` with `hybrid_new_m` and each architecture across trajectory versions on matched targets; finally compare `hybrid_new_m` with `hybrid_new_ms`. Match pretraining data within each source, objective, latent sizes, decoder/probe capacity, target instances and labeled subsets; report total encoder parameter counts rather than treating them as equal. STARS remains motion-only. This design tests encoder changes, trajectory-source changes and visual contribution to ours. A comparison of ours with visuals against motion-only STARS measures the overall system difference; it cannot establish that HST integrates identical visual inputs better than STARS. A visual STARS adapter is outside the current requested matrix. A head-only follow-up and random-frozen/direct-supervised controls follow a working primary comparison; do not expand every optional variant into a full sweep.

Use one seed for engineering smoke tests. Screen the models in the ordered 2A → 2B → 2C sequence with a modest repeated-seed run before expanding label budgets. Starting the next comparison requires a working, documented earlier pipeline, not a favorable score; preserve negative results. Final efficiency curves use saved subsets at 1%, 5%, 10%, 25%, 50% and 100%; report the actual counts and seeds. Match upstream ten-seed reporting where feasible and state any smaller run honestly. Pretrain each encoder once per seed/protocol/trajectory-source/modality configuration and reuse it across fractions. Equalize validation/model-selection budgets and keep test action scores out of selection. Freeze all model/protocol choices using development data before consulting final test action scores across the ordered experiments.

Report per-class support, precision/recall/F1, confusion matrices, accuracy, `macro_F1_3` over avoid/follow/not_consider, and `macro_F1_5_fixed` over all five fixed classes with explicit zero-support handling. Preserve an upstream class-union aggregate separately as `macro_F1_release` if necessary. Report `PA` as mean human vote probability assigned to the predicted class where vote distributions exist; it is not ordinary accuracy. Use paired seed/subset comparisons and recording/scene-grouped uncertainty. No overtake test examples means no claim of recognizing that class. Do not compare a five-class aggregate with STARS's approximately 0.503 three-class result.

Use HST-motivated short-history diagnostics at the same endpoint: current observation, approximately 0.5 s, approximately 1 s and full available history, omitting unsupported durations. Stratify by real position observations, visual coverage and time since detection. Natural short tracks are primary; identify artificial truncation/dropout separately. Retain all valid motion and represent missing visual features with masks. A missingness-only control is required if coverage strongly predicts labels.

Stage 2 labels summarize interaction windows. A shorter suffix recognizing the same window label is not instantaneous awareness estimation. A prefix predicting a later full-window label is a distinct early-prediction protocol. Do not shift labels silently or treat head orientation as causal proof of robot response. Success means comparable F1 with fewer action labels, or higher F1 at the same declared budget; improvement is not an acceptance prerequisite.

### 2.6 Outputs and acceptance gates

Deliver `source_map.md`, the exact module graph, pinned configurations/versions, input/timing/mask contracts, HST and STARS adapters, decoder/loss parity fixtures, pretrained checkpoints, frozen-probe checkpoints, saved budget subsets, per-instance predictions, coverage-aware results, and `stage2_experiment_report.md`. Include the five §2.0 run IDs, trajectory/modality settings, immutable grouped split, cross-source target intersections, exclusion counts and separate architecture/trajectory/visual comparisons in the run manifest and report.

The pilot may proceed to full runs only when: (1) released label–trajectory identities are traceable for 2A, new sensor-track identities are additionally traceable for 2B, and image/person links are traceable or explicitly masked for 2C; (2) feature fusion, alignment, two FSA blocks and robot-context fusion match the declared graph; (3) all missing/padded cases remain finite and human permutations only permute outputs; (4) the cross-framework decoder/loss fixture agrees within declared numerical tolerance and reconstruction gradients reach trainable encoders; (5) timestamps, coordinate conventions, hidden-input leakage and robot K/V masking pass substantive checks; and (6) probe fitting changes neither encoder weights nor normalization state. New-trajectory availability and visual coverage are not prerequisites for the released-motion 2A comparison.

Final reports must distinguish architecture, input modalities, reconstruction recipe, label access and split protocol. A visual-improvement claim requires paired held-out evidence on the same target set and cannot depend solely on discarding missing-visual people. A negative result is retained. Existing Stage 3 remains unchanged.

## Stage 3 — Person → robot training for both architectures

### 3.1 Establish the directional training targets

Build a label adapter for person → robot actions. On original SNS human annotations, the source is `q_person_action_pN`, not `q_robot_action_pN`. Preserve the vote distribution and declare how a hard target is chosen when needed, including ties.

This stage depends on having person → robot labels for a sufficient training pool. Supported inputs are a released and verified directional annotation set, subsequently supplied author labels/rules, or a separately documented labeling procedure with human-reviewed validation. The two-class public SNS obstruction heuristic is only a named weak-label baseline; it is not the unresolved five-class STARS generator and does not become directional by renaming its output.

Do not reinterpret the supplied STARS targets as person → robot targets without evidence. Do not train on all 60 SNS benchmark clips and report performance on those same clips. If a small human-labeled subset is used for training, use a distinct recording-grouped evaluation and label that protocol clearly.

Implement this label interface and the complete Stage 3 training/evaluation code even if the larger label set is unavailable. Mark data-dependent experiment runs as pending that input; continue Stage 1–2 and independent implementation work.

Audit class support before promising a five-class application estimator. The existing human person → robot collection has very limited minority-class support according to prior data inspection. Additional human-reviewed training/validation examples and, if needed, a separate enriched held-out test collection may be required. Keep the original SNS benchmark intact and report the new collection separately. Validate any automatic label source on human-reviewed development data from outside the final test recordings.

### 3.2 Train both encoders/readouts on the same new task

Start from the pretrained HST and STARS encoders, fit fresh person → robot action heads, and evaluate identical instances using the same label source, split, class mapping, and input history. The primary comparison keeps encoders frozen. A separately named fine-tuning experiment may follow with validation-selected settings.

Retain the trajectory-only HST control and STARS trajectory-only baseline. Our motion + skeleton + head model tests the contribution of visual cues. Report these input differences directly. Do not describe the actor-direction change alone as a new architecture.

Compare real human-annotation results separately from agreement with any automatic labeling rule. If weak labels are used for training, quantify their agreement on a separate human-reviewed validation set and provide the rule itself as a baseline. Rare action classes require support counts and uncertainty, rather than an unsupported claim of useful five-class performance.

### 3.3 Connect action estimates to the navigation framework

Export a causal inference interface returning per-person action probabilities, confidence/validity, person ID, prediction timestamp, and available history duration. Inputs must be restricted to observations already received at that timestamp. Maintain a consistent agent identity across calls and handle new agents and missing visual features.

Define the target's time semantics first: retrospective action over a history window, current action, or future action. SNS's clip-level annotation directly supports the first interpretation; it does not supply a frame-level current-action label at every timestamp. Use end-aligned annotated windows for the first replay, and obtain suitable labels or explicitly state a forecasting/proxy task before claiming instantaneous reactivity. Recompute inputs with online tracking/filtering instead of slicing a trajectory smoothed using future frames. A bidirectional Transformer over the already observed history is permissible; a future-dependent perception pipeline is not.

Five-class person → robot action and binary reactivity are different targets. The primary Stage 3 deliverable remains the requested action estimator. For integration with RCRA, specify a separate validated mapping/calibration or train an additional reactivity head. SNS `q_person_affected_pN` is a possible human-judgment target for that additional head; do not automatically equate not_consider with non-reactive, or every other action with reactive.

Export an encoder/head checkpoint and a minimal adapter for the framework's existing estimator interface. Record preprocessing, coordinate conventions, history duration, timestep policy, missingness handling, class order, and calibration with the model. Do not modify the navigation policy or add online gradient updates as part of this plan.

Evaluate the action estimator offline first, including short histories, occlusion, tracking dropout, and motion-only fallback. Measure end-to-end perception-to-prediction latency as well as neural-network latency. If the navigation simulator/framework is available, compare its existing estimator with the two new estimators under the same policy and navigation settings; report success/collision, efficiency, and estimator calibration. Claim downstream usefulness only after this evaluation.

Fit probability calibration only on independent validation labels and report reliability/Brier score or a suitable calibration metric. A Gaussian latent variance is not automatically calibrated action uncertainty. Specify how the framework handles stale or unavailable predictions using its existing fallback behavior. Where possible, include its existing estimator and an oracle-label condition to distinguish perception/classification errors from the policy's ability to use the signal; never present oracle information as deployable input.

### 3.4 Stage 3 outputs and acceptance

Deliver person → robot label manifests and provenance, both trained architecture variants, classification/calibration results, an inference adapter and example replay, latency measurements, and `stage3_framework_report.md`. Clearly list any run still blocked by missing directional training labels or unavailable framework integration.

Acceptance: both models learn the same directional target; training/test recordings remain separated; inference uses only available history; action probabilities integrate through a documented interface; and framework claims are supported by measured results rather than assumed from classification F1.

## Implementation layout and execution order

Adapt this proposed layout to the existing repository:

```text
configs/             # stage1, pretraining, probes, person-to-robot, inference
data/raw/            # immutable SCAND/STARS/SNS inputs; excluded from git
data/manifests/      # source assets, alignment, splits, labels and provenance
data/features/       # versioned cached trajectories and visual estimates
src/data/            # inventory, bag reading, alignment, extraction, adapters
src/models/          # HST adaptation, latent decoders, heads, STARS adapter
src/training/        # pretraining, frozen probes, optional fine-tuning
src/evaluation/      # metrics, budget sweeps, robustness, framework replay
tests/               # meaningful schema/alignment/model/metric checks
checkpoints/         # encoders, heads and preprocessing metadata
reports/             # audits, overlays, experiment results and blockers
```

Provide documented CLI commands for:

1. Inventory and pilot alignment; extract and inspect pilot visual features.
2. Bulk alignment/extraction of selected recordings; export canonical data.
3. Stage 2A: pretrain STARS and the HST hybrid on released STARS motion only; fit matched frozen probes. Keep an exact upstream reproduction separately named.
4. Stage 2B: retrain both on our new LiDAR + camera trajectories only. Stage 2C: retrain ours on those same trajectories plus masked skeletons. Run the paired label-budget comparisons in this order.
5. Import person → robot labels; fit/evaluate both heads; export and replay the estimator.

Commands must support configuration files, a pilot/sample limit, deterministic seeds, resumable feature caches, and separate output directories per protocol. Save checkpoints and a machine-readable progress record so interrupted processing/training can resume.

Required verification additionally covers the explicit observed-window mask, whole-feature versus joint validity, separate robot K/V masks and all-missing context, end-to-end pretraining gradients, and an upstream-module correspondence check. It also covers timestamp association and known offsets, coordinate transforms and angle wraparound, pedestrian-ID association, split/recording overlap, class-index mapping, invalid/missing feature masks and all-masked attention, interpolation provenance, removal of hidden targets from derived features, human-agent permutation equivariance, frozen encoder parameters/normalization state, label-budget reproducibility, and hand-computable F1/PA examples. Test these substantive failure modes rather than mirroring implementation details.

The first Stage 2 milestone is a verified released-motion tensor/mask/label adapter and small end-to-end STARS-versus-hybrid latent/probe runs (2A). The accepted Claude Stage 1 dataset supplies the new-trajectory 2B and masked-skeleton 2C runs afterward. Expand only after the preceding pipeline works; keep unresolved label provenance visible without allowing it to prevent the authorized dataset and architecture work.

## Completion checklist and scope boundaries

- [ ] Stage 1: a verified source-bag/frame/person mapping, cached visual estimates with provenance, measured time spacing, coverage report, preserved splits/labels, and reproducible data export.
- [ ] Stage 2: the HST-based latent encoder and shared relational decoder, retrained STARS and hybrid motion-only models on released trajectories (2A), both on new LiDAR + camera trajectories (2B), ours with visual cues on the same new trajectories (2C), frozen matched heads, cross-source target controls, short-history results, and declared label access/metrics.
- [ ] Stage 3: an explicit person → robot label source, both architectures trained/evaluated on the same target, causal replay/export, calibrated application interface, and framework evaluation when available.
- [ ] The final report lists actual completed runs and remaining external dependencies; neither a code stub nor a proposed method is reported as an achieved experiment.

Do not add a new dataset-collection campaign, a new pose-estimation network, a robot navigation policy, or a broad hyperparameter search to the initial implementation. Additional annotation for the existing directional task is a bounded data dependency to specify and track. Preserve the user's original three stages and prioritize a verified minimal result over speculative complexity.
