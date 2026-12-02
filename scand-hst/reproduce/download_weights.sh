#!/bin/bash
# Download every third-party model weight the pipeline needs from its official source and check its sha256 (the exact files this project used).
#   bash scand-hst/reproduce/download_weights.sh            # all
#   SMPL_PKL=/path/to/SMPL_NEUTRAL.pkl bash ...              # also convert your registered SMPL model (see below)
# Destinations: scand-hst/models/ (YOLO12m, BlazePose, YuNet, Multi-Transmotion), ~/.torch/iopath_cache (ViTDet-H, where detectron2 looks),
# ~/.cache/4DHumans (HMR 2.0 + SMPL, where 4D-Humans looks). VoxelNeXt is fetched automatically by torch-pointcloud on first use.
set -euo pipefail
cd "$(dirname "$0")/.."                       # scand-hst/
M=${SCAND_MODELS:-models}; mkdir -p "$M"

get() {  # url dest sha256
  local url=$1 dst=$2 want=$3
  if [ -f "$dst" ] && echo "$want  $dst" | sha256sum -c --status -; then echo "[ok  ] $dst"; return; fi
  mkdir -p "$(dirname "$dst")"; echo "[get ] $url"; curl -L --fail --retry 3 -C - -o "$dst.part" "$url" && mv "$dst.part" "$dst"
  echo "$want  $dst" | sha256sum -c - || { echo "checksum mismatch for $dst (upstream file changed?)"; exit 1; }
}

# camera person detector + tracker (Stage 1 bulk): Ultralytics YOLO12m (AGPL-3.0)
get https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo12m.pt "$M/yolo12m.pt" 4c6d179786eddf6134ee469ae2f4ce04cbe4e9d1a47d6b669d9cd6b9c6c513d8
# skeletons + body/head yaw for the survey visual cues: MediaPipe BlazePose heavy (Apache-2.0)
get https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task "$M/pose_landmarker_heavy.task" 64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b
# face check behind the head cue: OpenCV YuNet 2023mar (MIT)
get https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx "$M/face_detection_yunet_2023mar.onnx" 8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4
# Multi-Transmotion pretrained checkpoint (baseline; GPL-3.0)
get https://github.com/vita-epfl/multi-transmotion/releases/download/ckpt/release_v1.zip "$M/mt_ckpt/release_v1.zip" fde1d81fbc05851ce5cd4d2610751f9828c0bd7a93c2e5bf40305b7bfbe581e4
[ -f "$M/mt_ckpt/release/checkpoints/final_pre_train_ckpt.pth.tar" ] || (cd "$M/mt_ckpt" && unzip -q -o release_v1.zip)
# ViTDet-H Cascade Mask R-CNN (PHALP's detector, 2.8 GB; Apache-2.0) into detectron2's iopath cache
get https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl \
    "$HOME/.torch/iopath_cache/detectron2/ViTDet/COCO/cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl" 8601bc52000c8a87960f3db6a9672596c5e06ce33bc30a3b8f96a96efe42ae60
# HMR 2.0b (4D-Humans data bundle, 2.7 GB) into ~/.cache/4DHumans
H="$HOME/.cache/4DHumans"
get https://www.cs.utexas.edu/~pavlakos/4dhumans/hmr2_data.tar.gz "$H/hmr2_data.tar.gz" 0fdf9e66ec97503fe1b995f4942e021a6df748f4ccbc5574718742d975a6e19b
[ -f "$H/logs/train/multiruns/hmr2/0/checkpoints/epoch=35-step=1000000.ckpt" ] || tar -xzf "$H/hmr2_data.tar.gz" -C "$H"

# SMPL neutral body model: licence forbids redistribution, so it must be downloaded by you after free registration.
S="$H/data/smpl/SMPL_NEUTRAL.pkl"
if [ -n "${SMPL_PKL:-}" ]; then uv run --with numpy --with scipy python reproduce/convert_smpl.py "$SMPL_PKL" "$S"; fi
if [ -f "$S" ]; then echo "[ok  ] $S"; else cat <<EOF
[TODO] SMPL model missing ($S). HMR 2.0 (visual cues on the camera tracks, Multi-Transmotion pose input) needs it:
       1. register at https://smplify.is.tue.mpg.de and download the neutral model basicModel_neutral_lbs_10_207_0_v1.0.0.pkl (as 4D-Humans says)
       2. SMPL_PKL=/path/to/basicModel_neutral_lbs_10_207_0_v1.0.0.pkl bash scand-hst/reproduce/download_weights.sh   (converts it to $S)
EOF
fi
echo "Weights done."
