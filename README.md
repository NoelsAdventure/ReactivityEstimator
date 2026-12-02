# social-nav

Research workspace for **estimating how pedestrians react to a mobile robot** (does a person *avoid* the robot?) from robot-mounted camera and LiDAR data. It combines the SCAND robot dataset, the SocialNav-SUB human survey labels, the STARS interaction encoder and Google's Human Scene Transformer (HST).

**Our method is in [`scand-hst/ours/`](scand-hst/ours/README.md)**. To rebuild every result from public downloads, see [REPRODUCE.md](REPRODUCE.md); the rest of [`scand-hst/`](scand-hst/README.md) is data preparation, baselines and analyses. The other code folders are upstream projects that you clone yourself (not part of this repo; see Getting started).

## Layout

```
social-nav/
  scand-hst/                 SCAND + HST + STARS pipeline, analyses, results (see scand-hst/README.md)
    ours/                    OUR METHOD: Hybrid encoder, heuristic label, visual cues, estimator (see scand-hst/ours/README.md)
  stars/                     (clone yourself) ut-amrl/stars, STARS paper code (GNN-VAE + linear probes)
  human-scene-transformer/   (clone yourself) google-research/human-scene-transformer
  scand-hst/third_party/multi-transmotion/   (clone yourself) vita-epfl/multi-transmotion
  patches/                   our local edits to those upstream clones (see patches/README.md)
  datasets/                  data, NOT in git (348 GB); only datasets/tools/ and datasets/README.md are tracked
```

## Getting started

```bash
git clone https://github.com/NoelsAdventure/ReactivityEstimator.git social-nav
cd social-nav
# upstream code, at the commits this work used
git clone https://github.com/ut-amrl/stars.git stars && git -C stars checkout 13d840c
git clone https://github.com/google-research/human-scene-transformer.git && git -C human-scene-transformer checkout f60bc7f
git clone https://github.com/vita-epfl/multi-transmotion.git scand-hst/third_party/multi-transmotion && git -C scand-hst/third_party/multi-transmotion checkout 83fe814
# optional: our local edits to those clones
git -C stars apply ../patches/stars-local-changes.patch
git -C human-scene-transformer apply ../patches/human-scene-transformer-local-changes.patch
```

`bash scand-hst/reproduce/00_envs.sh` does these clones and builds all Python environments. Then download the data and weights (`bash scand-hst/reproduce/01_download.sh`, see [`datasets/README.md`](datasets/README.md)) and follow [REPRODUCE.md](REPRODUCE.md) to rebuild the visual cues, retrain every model and regenerate every result.

## What is not in git

| Not tracked | Why | Where it lives |
|---|---|---|
| `datasets/*` (except `tools/`, `README.md`) | 348 GB of raw and derived data | local disk; download scripts in `datasets/tools/` |
| `SMPL_NEUTRAL.pkl`, `*.pkl` | SMPL body model licence forbids redistribution | download from the SMPL site after registering |
| model weights (`*.pt`, `*.pth*`, `*.ckpt`, `*.onnx`, `*.tflite`, `*.task`, `scand-hst/models/`) | large binaries | re-download or retrain (see scand-hst/README.md) |
| figures, videos, arrays (`*.png`, `*.jpg`, `*.mp4`, `*.html`, `*.npz`, `*.npy`, `*.parquet`) | generated outputs | regenerate with the scripts; numeric results (`*.json`, `*.md`, `*.csv`) in `scand-hst/reports/` are tracked |
| `stars/`, `human-scene-transformer/`, `scand-hst/third_party/multi-transmotion/` | upstream code with its own git history | clone from upstream (Getting started) |
| `stars/.venv`, logs, caches | local | |

## Conventions

- Papers read datasets through paths or symlinks (`stars/data -> ../datasets/stars_release`); they never own raw data. A new dataset goes in `datasets/<name>/` with its download script in `datasets/tools/`.
- `stars/` commands run through its container: `cd stars && ./container cmd '...'`. Only `datasets/stars_release` is visible inside it.
- GPU jobs: start them one at a time (a GPU dropped off the bus when many were launched together); use the sequential launchers in `scand-hst/stage2/launchers/`.
