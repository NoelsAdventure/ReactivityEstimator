# scand-hst

**Our method is in [`ours/`](ours/README.md)** (encoder, heuristic label, visual cues, estimator). This folder holds everything around it.

Estimating whether a pedestrian **avoids** a mobile robot ("person→robot avoid"), and how the robot affects people ("robot→person"), from the SCAND Spot robot's camera and LiDAR. The pipeline aligns SCAND with the STARS and SocialNav-SUB (SNS) labels, builds camera/LiDAR person tracks, trains interaction encoders (STARS and our HST-backbone **Hybrid**, "Ours"), and evaluates them against the SNS human survey (399 people, 64 avoid).

## Pipeline

| Stage | What | Code |
|---|---|---|
| 1. Alignment | SCAND bags → odometry/camera cache; STARS episodes and SNS clips aligned to bag time; camera calibration | `src/scand_hst/` (`bag_cache`, `align`, `calib`, `build`) |
| 1b. Perception | Person tracks on all bags: YOLO12m + ByteTrack identities, ViTDet-H boxes + HMR 2.0 positions/body yaw (`best_bags`), VoxelNeXt LiDAR, camera+LiDAR fusion (`unify_*`) | `src/scand_hst/` |
| 1c. Matching | STARS/SNS people ↔ our tracks | `match_core`, `match_stars`, `validate_sns`, `export_matches` |
| 2. Encoders | **Ours: Hybrid encoder** (HST backbone + robot context + STARS objective); baselines: retrained STARS, forecast and ACI-attention variants, Multi-Transmotion | `ours/encoder/`, `ours/train_encoder.py`; baselines in `stage2/`, `src/scand_hst/mt/` |
| 3. Person→robot | **Ours: heuristic label, visual cues, estimator**; survey evaluation, timeline video | `ours/labels.py`, `ours/cues.py`, `ours/estimator.py`; evaluation in `stage2/`, `stage2/p2r/` |

Details of every module are in the module docstrings.

## Layout

```
scand-hst/
  ours/                OUR METHOD (see ours/README.md)
    encoder/           Hybrid encoder (TensorFlow): backbone.py, model.py, data.py
    train_encoder.py   label-free pretraining + frozen latents
    labels.py          heuristic label "Ours" (rule-v3 + veto), one implementation
    cues.py            visual-cue features
    estimator.py       classifier on [latent | cues]
  src/scand_hst/       Stage 1 package: alignment, perception, tracking, matching (python -m scand_hst.<module>)
    mt/                Multi-Transmotion windows, fine-tuning, evaluation
  stage2/              Stage 2+ code; shared modules and main pipeline at the top level (see stage2/README.md)
    p2r/ survey/ latent/ aci/ timeline/ training/   analyses and figures by topic
    launchers/         sequential GPU job queues (*.sh)
  scripts/             other job queues (Multi-Transmotion fine-tuning)
  tests/               pytest suite (Stage 1 + MT)
  configs/             stage1.yaml
  reports/             results: *.json / *.md / *.csv tracked; figures and videos regenerated, not tracked
  third_party/         CODa-16 build patch + notes; clone multi-transmotion here (root README)
  models/              downloaded weights (not tracked)
  logs/                run logs (not tracked)
```

## Environments

| Env | Python | Used for | Install |
|---|---|---|---|
| `~/venvs/scand-hst` | 3.10 | Stage 1, perception, analyses, figures | `uv venv ~/venvs/scand-hst -p 3.10 && uv pip install -r requirements.txt --python ~/venvs/scand-hst/bin/python` |
| `~/venvs/stage2` | 3.11 | TensorFlow Hybrid encoder training/embedding | `uv pip install -r stage2/requirements-stage2.txt`; then `source stage2/env.sh` (sets the CUDA library paths) |
| `~/venvs/phalp` | | ViTDet-H + HMR 2.0 (4D-Humans) perception runs | see `src/scand_hst/best_bags.py` docstring; needs `SMPL_NEUTRAL.pkl` (not in git) |
| `stars/` container | | STARS pretraining and probes | `cd ../stars && ./container cmd '...'` |

Weights not in git: BlazePose `models/pose_landmarker_heavy.task` (storage.googleapis.com/mediapipe-models), YOLO weights, HMR 2.0 / 4D-Humans checkpoints (`~/.cache/4DHumans`), Multi-Transmotion checkpoint (`models/mt_ckpt/`).

## Running

```bash
source ~/venvs/scand-hst/bin/activate; cd scand-hst
PYTHONPATH=src python -m pytest -q tests                      # tests
PYTHONPATH=src python -m scand_hst.build --config configs/stage1.yaml --pilot   # Stage 1 rebuild (no --force unless intended)
SNS_DIR=sns_native_all_filled PYTHONPATH=src:stage2 python stage2/p2r/f1_by_observed_steps.py   # a typical analysis
```

Every script's docstring ends with its exact run line. Analysis scripts read derived data from `../datasets/scand_stars_aligned/` and write to `reports/`. GPU jobs: one at a time, through `stage2/launchers/*.sh` (some refuse GPU 3; never use it).

## Main results (survey: 399 people, 64 avoid)

**Heuristic label "Ours" (rule-v3 + veto, `ours/labels.py`):** avoid = (A or B) and not vetoed.
- A, near pass: constant-velocity predicted closest approach < 1.75 m and closing > 0.1 m/step (first 10 window rows).
- B, head-on: speed ≥ 0.3 m/s, velocity cosine with the robot < −0.7, distance < 5 m (last 0.8 s).
- Veto: body facing away (cosine < −0.5), no body observation, or walking the robot's way (cosine > 0.7).

| Estimator | Survey F1 (avoid) |
|---|---|
| Heuristic rules (Ours), applied directly | **0.58** |
| Hybrid + visual cues, trained on Ours labels (3,672 people), tested on survey | 0.47 ± 0.05 |
| STARS, survey cross-validation | 0.43 ± 0.02 |
| Hybrid + visual cues, survey cross-validation | 0.39 ± 0.01 |
| SNS public heuristic (path crossing) | 0.05 |

On the heuristic labels themselves (5-fold recording-grouped CV, 3,672 people): Ours + visual cues 0.79, Ours 0.77, STARS 0.76, MT 0.63. Figures: `stage2/p2r/f1_distance_ours.py`, `stage2/f1_distance_survey_cv4.py`, `stage2/f1_distance_v3train_survey.py`, `stage2/latent/latent_p2r_v3_3x1.py`.
