# Reproducing the results

Everything in the main comparison can be rebuilt from public downloads: **Ours** (Hybrid encoder ± visual cues, the rule-v3 + veto heuristic, the estimator), **STARS** retrained (± visual cues), **STARS + HST forecast**, **Hybrid + HST forecast**, **Multi-Transmotion** (trajectory and pose), and the heuristic baselines (Ours, SocialNav-SUB).

All scripts live in [`scand-hst/reproduce/`](scand-hst/reproduce/). Each step is resumable: finished parts leave a marker in `scand-hst/logs/reproduce/done/` and are skipped on re-runs (`FORCE=1` redoes them), and every step logs to `scand-hst/logs/reproduce/<step>.log`.

## Requirements
- Linux, one NVIDIA GPU (≥ 24 GB recommended for ViTDet-H + HMR 2.0), CUDA 12 drivers, [`uv`](https://docs.astral.sh/uv/), git, curl
- about **300 GB** of disk (280 GB SCAND bags, ~10 GB derived data, ~8 GB weights)
- a free registration at [smplify.is.tue.mpg.de](https://smplify.is.tue.mpg.de) for the SMPL body model (its licence forbids redistribution; HMR 2.0 needs it)

## Steps

| # | Command (from the repo root) | What it does | Time (rough, 1 GPU) |
|---|---|---|---|
| 0 | `bash scand-hst/reproduce/00_envs.sh` | 4 Python envs in `~/venvs` (override with `VENVS=`) + upstream clones at the commits used: STARS 13d840c, HST f60bc7f, Multi-Transmotion 83fe814, PHALP 96f7e6c, 4D-Humans efe18de (+ our patches) | ~30 min |
| 1 | `SMPL_PKL=/path/to/basicModel_neutral_lbs_10_207_0_v1.0.0.pkl bash scand-hst/reproduce/01_download.sh` | datasets (SocialNav-SUB, STARS release, 109 SCAND bags from the Hugging Face mirror, HST checkpoints) and weights (YOLO12m, BlazePose, YuNet, ViTDet-H, HMR 2.0, Multi-Transmotion), all sha256-checked; converts SMPL | download-bound |
| 2 | `bash scand-hst/reproduce/02_stage1.sh` | Stage 1: odometry/camera alignment, camera people (YOLO12m + ByteTrack + BlazePose), LiDAR people (VoxelNeXt), STARS ↔ track matching | several hours |
| 3 | `bash scand-hst/reproduce/03_visual_cues.sh` | **visual cues**: ViTDet-H + HMR 2.0 body/head yaw on every bag (heuristic set), BlazePose body/head yaw for the 399 survey people | ~4–10 h (ViTDet-H + HMR 2.0 on 241k frames) |
| 4 | `bash scand-hst/reproduce/04_stores.sh` | Stage 2 store, HST forecast store, Multi-Transmotion windows, behaviour set (3,672 people), timeline windows | ~1–2 h |
| 5 | `bash scand-hst/reproduce/05_train.sh` | train Ours ×3 seeds, STARS ×3, the two forecast runs, Multi-Transmotion ×2 | about a day |
| 5' | `bash scand-hst/reproduce/get_checkpoints.sh` | **or** download our trained checkpoints (GitHub release `checkpoints-v1`, 245 MB) instead of step 5 | minutes |
| 6 | `bash scand-hst/reproduce/06_embed.sh` | embed survey / timeline / heuristic people with every frozen encoder | ~1 h |
| 7 | `bash scand-hst/reproduce/07_results.sh` | every figure and table, then `check_results.py` compares the numbers with the committed `scand-hst/reports/*.json` | ~1 h |

Options: `GPU=1` picks the GPU (jobs always run one at a time), `RECS="44 67"` restricts the per-recording steps to some bags for a quick trial, `SEEDS="0"` trains/embeds one seed.

## What "reproduced" means
- **Labels, rules, counts** (the rule-v3 + veto label, SocialNav-SUB heuristic, avoid counts) are deterministic: identical.
- **With our checkpoints (step 5')** every model number is identical (`check_results.py` exact mode).
- **With retrained encoders (step 5)** GPU training is not bit-for-bit deterministic, so model numbers match within the seed spread (checked at ±0.05).
- Perception runs in fp16 on the GPU; ViTDet-H / HMR 2.0 outputs can differ in the last digits between GPUs.

## Known limits
- `scand-hst/reproduce/frozen/sns_box_link.csv` (survey person ↔ camera track, timeline only) is shipped as a file because its script was lost; see the README there.
- The camera calibration files (`scand-hst/reports/camera_calibration_known_K.json`, `camera_calibration_lidar.json`) are reused from git; refitting them is circular with Stage 1 and not part of the pipeline.
- Licences of third-party weights are their authors' (YOLO12m AGPL-3.0, Multi-Transmotion GPL-3.0, SMPL registration-only, others as published upstream); the scripts download them from the official sources and do not redistribute them.
