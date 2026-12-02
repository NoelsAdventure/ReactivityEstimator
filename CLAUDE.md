# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Workspace

`social-nav/` is not a single project. It is a workspace holding one folder per paper plus shared datasets (see `README.md`). The workspace root is not a git repo; `stars/` and `human-scene-transformer/` are separate git clones with their own dependencies and their own docs. `scand-hst/` (our own method code) is also not a git repo, so there is no history to fall back on: be careful with overwrites and `--force` rebuilds. `plan/` holds the method plan (`SCAND_HST_STARS_implementation_plan.md`), `human.md`, `HST_Replication_and_Robot_Conditioning_Plan.md` and `multi_transmotion_claude_plan.md`; read the plan before starting a new stage. Work inside the relevant sub-project, and read its `CLAUDE.md`/`README.md` first.

- `stars/` — STARS paper code (GNN-VAE pretraining + linear probes on SEAN/SocialNav-SUB). Has its own detailed `stars/CLAUDE.md`.
- `human-scene-transformer/` — Google's HST trajectory predictor (upstream clone, see its README/CONTRIBUTING).
- `scand-hst/` — our SCAND + HST + STARS pipeline (Stage 1 data alignment, unified tracks, Stage 2 models); sections below. Many one-off experiment scripts live in `src/scand_hst/` (pose/HMR2/SNS comparisons) and `stage2/` (`abl_*.sh` ablation launchers); the modules listed below are the pipeline, the rest are experiments.
- `datasets/` — shared data, owned by no paper:
  - `scand/` raw SCAND ROS bags (280 GB; do not copy or scan casually)
  - `socialnav_sub/` clone of LARG/SocialNavSUB; its `data/` is the Hugging Face download
  - `socialnav_sub_videos/` rendered videos (output of `tools/make_socialnav_sub_video.py`)
  - `stars_release/` STARS authors' bundle (HDF5 files, split indices, pretrained checkpoint)
  - `tools/` dataset scripts (download, video rendering)
  - `_leftovers/` stale downloads, safe to delete

## Conventions

- Papers read datasets via paths or symlinks (`stars/data -> ../datasets/stars_release`); they do not own raw data. Adding a paper: clone it as a sibling of `stars/` and point its data path at `datasets/<name>`. Adding a dataset: create `datasets/<name>/` and put download/conversion scripts in `datasets/tools/`.
- `stars/` commands must run through its container: `cd stars && ./container cmd '...'`. Docker follows the `data` symlink, so only `stars_release` is visible inside the container; raw SCAND and SocialNav-SUB are not mounted.
- Dataset tools are standalone scripts run with `uv run --with ...` from the workspace root (usage in the script docstring), e.g. `uv run --with opencv-python-headless --with numpy --with imageio-ffmpeg datasets/tools/make_socialnav_sub_video.py --direction robot|person`. `download_socialnav_sub.py` fetches `michaelmunje/SocialNav-SUB` into `datasets/socialnav_sub/data`.

## scand-hst (Stage 1 dataset preparation)

Env: `source ~/venvs/scand-hst/bin/activate; cd scand-hst; PYTHONPATH=src python -m scand_hst.<module>`; tests: `PYTHONPATH=src python -m pytest -q tests` (single test: `... pytest -q tests/<file>.py::<test_name>`). Modules: `inventory` (STARS/SNS label audit), `bag_inventory`, `bag_cache` (odom/image timestamps -> `datasets/scand_stars_aligned/v0_pilot/bag_cache/`), `align` (STARS episode / SNS clip -> bag odom + camera frames), `calib` (ESTIMATED front-camera model; bags record none), `associate` (person<->track evidence, never auto-accepted), `manifests`, `features`, `render`, `splits` (recording-grouped split), `depth_lift` + `matching_test` (negative result: depth positions no better than the ground-plane model), `review_page` (builds `reports/stage1_review.html`, published as an artifact with a `reviews` db), `build` (rebuild: `python -m scand_hst.build --config configs/stage1.yaml --pilot [--force]`), `extract_pose` (BlazePose; needs `scand-hst/models/pose_landmarker_heavy.task`, gitignored, from storage.googleapis.com/mediapipe-models).

Verified alignment facts (see `scand-hst/reports/alignment_pilot.json`): STARS robot rows and SNS `traj_data.pkl` positions are exact `/odom` samples (residual ~1e-7 m), taken every 4-5 odom samples (~3.8 Hz, 20 rows = ~5 s). Frame times come from nearest `/image_raw/compressed` (1280x720, ~30 Hz); SNS JPEGs are the original-resolution bag frames (pixel MSE ~1.5 vs >300 for neighbours). `interpolated: true` does not mean the rows are resampled in time.

Bulk + matching modules (all 109 bags; outputs under `datasets/scand_stars_aligned/v1_bulk/rec<N>/` and `v1_match/`): `calib_k` (provided K, estimated height/pitch), `bulk` (YOLO12m+ByteTrack camera people, BlazePose/YuNet cues, lidar clusters), `lidar_det` (VoxelNeXt nuScenes pedestrians, not CenterPoint), `tracks` (lidar re-tracked at score>=0.3), `bev_video`, `compare_video`, `sns_video`, `stars_align_all` (all 3,052 STARS episodes to bag odom; 3,027 unique), `match_core` + `validate_sns` (thresholds frozen on SNS with IoU-verified camera tracks) + `match_stars` (person_matches.parquet: verified/probable/lidar_candidate/ambiguous) + `export_matches` (person_frame_alignment.parquet, labels.jsonl, reports/match_report.md) + `match_video`. Order: `bulk`, `lidar_det`, `tracks`, `stars_align_all`, `validate_sns`, `match_stars`, `export_matches`. Camera ground-plane extrinsics are estimated (fit to PHALP) and disagree with lidar by ~1.6-2.2 m in range; position-only matching is weak (SNS: top-1 74% joint, 96.6% precision at 33% recall for `verified`).

Stage 2 (hybrid HST encoder + STARS objective): `scand_hst/stage2_data.py` builds `datasets/scand_stars_aligned/v1_stage2/stage2_v1.npz` (all 3,052 STARS episodes, padded people, NaN-missing skeletons with a link tier, `release` and recording-grouped `controlled` splits, train-only normalisation). TensorFlow code is in `scand-hst/stage2/` and needs `source scand-hst/stage2/env.sh` (separate venv `~/venvs/stage2`, TF 2.21 + legacy Keras, `LD_LIBRARY_PATH` for the pip CUDA libs). `source_map.md` there lists what is built (HST backbone) and pending (robot context, Gaussian heads, STARS decoder/loss, probe). HST embeds the step index; its `timestep` setting is never read.


Unified camera + LiDAR person tracks (`datasets/scand_stars_aligned/v1_unified/rec<N>/`, schema in `scand-hst/reports/unified_schema.md`, pilot in `reports/unify_pilot_report.md`): `unify_lidar` (past-only Kalman tracks over the cached VoxelNeXt detections), `unify_assoc` (baseline = old bearing-agreement rule on all pairs; `jrmot_lite` = JRMOT-INSPIRED association, not a reproduction: per-frame gating, projected-box overlap, Hungarian with a dummy cost, JPDA-lite soft probabilities, multi-frame evidence, ambiguous allowed), `unify_calib` (timing curve + 5-parameter calibration refit; no camera-lidar offset resolvable, refit tuned on recordings 25/63/99 only), `unify_cues` (observations table, camera yaw -> robot/odom frame, bone-length / yaw-jump / second-difference checks, causal filtered yaw; head, body and walking heading are separate columns), `unify_pilot`, `unify_render` (overlays), `unify_report`. A link needs mean bearing residual <= 1.5 deg (chosen against placebo links on the tuning recordings). Commands are at the end of `reports/unify_pilot_report.md`. The 52 box-linked SNS people and the lidar-gap test sets live in `v1_stage2b/stage2b/sns_lidar_{gap,box}`.

Envs at a glance: `~/venvs/scand-hst` (Stage 1, unified tracks), `~/venvs/stage2` (TF, via `stage2/env.sh`), `~/venvs/phalp` (SNS detector matching), `stars/` container (STARS pretraining/probes). Other venvs exist for single tools: `centerpoint`, `lidardets`, `rtmw`, `hf-download`; check the script's docstring/imports before picking one. Stage 2 scripts in `scand-hst/stage2/` run as `python stage2/<script>.py` after sourcing `env.sh`; `common.py` holds shared helpers.

## Running GPU jobs

Never start many trainings/ablations at once: ramp up one at a time (GPU3 fell off the bus when many were launched together). Stage 2 `abl_*_seq.sh` scripts exist to run jobs sequentially; use them rather than backgrounding jobs in parallel. If `./container` fails with a CDI/OCI error, the GPU is in a bad state, not the container config.
