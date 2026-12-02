# Stage 2 source map (draft)

HST pinned at `f60bc7f`, STARS at `13d840c`. Status as of 2026-10-29. "Adapter" marks anything that is not an unchanged upstream module.

| Hybrid component | Upstream source | Local implementation | Adapter | Status |
| --- | --- | --- | --- | --- |
| Input contract (positions, heading, skeleton, elapsed time, masks) | n/a | `scand_hst/stage2_data.py` -> `v1_stage2/stage2_v1.npz` | NEW | built |
| Preprocess (NaN to `has_data`, hidden-step mask) | HST `model/preprocess.py` `PreprocessLayer` | used unchanged in `ours.encoder.backbone.HumanBackbone` | explicit all-false `is_hidden` | built |
| Position encoder | HST `AgentPositionEncoder` | unchanged | z = 0 supplied as third coordinate | built |
| Heading encoder | HST `Agent2DOrientationEncoder` | unchanged | input is trajectory heading, not head direction | built |
| Skeleton encoder | HST `AgentKeypointsEncoder` | unchanged | input is BlazePose WorldLandmarks (camera frame, hip-centred), whole-feature mask | built |
| Temporal encoder | HST `AgentTemporalEncoder` (embeds step index; `ModelParams.timestep` is never read) | `ElapsedTimeEncoder` | NEW: measured elapsed seconds over a 0.2569 s reference spacing | built |
| Feature fusion | HST `FeatureAttnAgentEncoderLearnedLayer` (key size 128) | subclass swapping the temporal encoder | as above | built |
| Self-alignment | HST `AgentSelfAlignmentLayer` (key size 32, mask `has_data`) | unchanged | none | built |
| Two self-attention blocks | HST `SelfAttnTransformerLayer`, flatten=True | unchanged | none | built |
| Mode induction, later blocks, prediction head | HST | removed | cut before `multimodality_induction` | n/a |
| Robot context (encoders, cross-attention to robot tokens, valid-key mask) | HST `SceneNonMultimodalCrossAttnTransformerLayer` | not yet | NEW (mask added, all-missing bypass) | pending |
| Masked temporal mean, mean and log-variance heads | n/a | `HybridVAE.encode` | NEW | built |
| Edge decoder, reconstruction loss, KL schedule | STARS `unified_gnn_vae_v1.py`, `train_unified_gnn_vae_v3.py` | not yet | numerical parity fixture against PyTorch required | pending |
| Frozen probe `Linear(256, 5)` | STARS `train_snsb_linear_probe_v3.py` | not yet | none | pending |

## Checks run on the backbone (real STARS windows, 12 episodes, 21 agent slots)

- Output finite, including with every skeleton missing and with padded agent slots.
- Permuting agent slots changes real-person outputs by at most 9e-5 (float noise).
- Adding 3 padded agents changes real-person outputs by at most 5.5e-5.
- Changing skeleton values with the same masks moves the hidden vectors of people who have skeletons (max 0.63) and, much less, people who do not (0.019, through attention to others).
- Stretching the elapsed time by 1.5 changes hidden vectors (max 2.4), so measured time reaches the output.
- Backbone parameters: 654,536 (width 128). The released STARS checkpoint has 4.02 M.

## Conventions to keep in mind

- Positions and heading are in the robot frame at the episode's first row. Skeleton coordinates are in the camera frame, hip-centred; they were not rotated into the robot frame.
- A person's skeleton is supplied only when the match is `strong` (tier 3). Verified and probable links are stored with their tier and masked by default.
- Environment: `source scand-hst/stage2/env.sh` (TensorFlow 2.21, legacy Keras, CUDA libraries from pip packages on `LD_LIBRARY_PATH`). Without it TensorFlow silently runs on CPU.

## Note on the released checkpoint

`datasets/stars_release/best_model_optuna.pt` is the homogeneous `models/hgnn_combined_v2.py` model (TransformerConv, 40-step input), not
`unified_gnn_vae_v1.py`. Stage 2A retrains `unified_gnn_vae_v1.py` (the README's combined pipeline, whose relation-type decoder the plan describes)
with the checkpoint's sizes. It is a retrain, not a reproduction of the released weights.
