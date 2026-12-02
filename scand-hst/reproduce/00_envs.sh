#!/bin/bash
# Step 0: Python environments + upstream code clones (pinned commits). Needs uv, git, CUDA 12.x drivers. Run once.
#   scand-hst   (py3.10) Stage 1, perception glue, STARS, Multi-Transmotion, analyses       <- scand-hst/requirements.txt
#   stage2      (py3.11) TensorFlow 2.21 Hybrid encoder ("Ours") + HST                       <- scand-hst/stage2/requirements-stage2.txt
#   phalp       (py3.10) ViTDet-H + HMR 2.0 perception (visual cues)                         <- reproduce/requirements-phalp.txt (+ detectron2 @247691a)
#   centerpoint (py3.10) VoxelNeXt LiDAR detector (torch-pointcloud 0.0.18)                  <- reproduce/requirements-centerpoint.txt
source "$(dirname "$0")/_common.sh"
mkenv() {  # name python requirements [extra uv args]
  local n=$1 py=$2 req=$3; shift 3
  [ -x "$VENVS/$n/bin/python" ] || uv venv -q "$VENVS/$n" -p "$py"
  uv pip install -q --python "$VENVS/$n/bin/python" --index-strategy unsafe-best-match "$@" -r "$req"
  echo "[ok  ] env $n"
}
clone() {  # url dir commit
  [ -d "$2/.git" ] || git clone -q "$1" "$2"; git -C "$2" checkout -q "$3"; echo "[ok  ] $2 @ $3"
}
# upstream code (not part of this repo)
clone https://github.com/ut-amrl/stars.git "$ROOT/stars" 13d840c
clone https://github.com/google-research/human-scene-transformer.git "$ROOT/human-scene-transformer" f60bc7f
clone https://github.com/vita-epfl/multi-transmotion.git "$SCAND/third_party/multi-transmotion" 83fe814
clone https://github.com/brjathu/PHALP.git "$SCAND/third_party/PHALP" 96f7e6c
clone https://github.com/shubham-goel/4D-Humans.git "$SCAND/third_party/4D-Humans" efe18de
git -C "$ROOT/stars" apply --check "$ROOT/patches/stars-local-changes.patch" 2>/dev/null && git -C "$ROOT/stars" apply "$ROOT/patches/stars-local-changes.patch" || true
git -C "$ROOT/human-scene-transformer" apply --check "$ROOT/patches/human-scene-transformer-local-changes.patch" 2>/dev/null && git -C "$ROOT/human-scene-transformer" apply "$ROOT/patches/human-scene-transformer-local-changes.patch" || true
# environments
mkenv scand-hst 3.10 requirements.txt
mkenv stage2 3.11 stage2/requirements-stage2.txt
mkenv phalp 3.10 reproduce/requirements-phalp.txt --extra-index-url https://download.pytorch.org/whl/cu128
mkenv centerpoint 3.10 reproduce/requirements-centerpoint.txt
echo "Environments ready in $VENVS. Next: bash datasets/tools/download_all.sh && bash scand-hst/reproduce/download_weights.sh"
