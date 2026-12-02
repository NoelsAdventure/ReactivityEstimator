# Shared settings for the reproduce/ scripts (sourced, not run).
#   GPU=0          which GPU to use (jobs run one at a time; GPU 3 is refused on the original machine)
#   VENVS=~/venvs  where the four Python environments live (made by 00_envs.sh)
#   RECS="44 67"   restrict per-recording steps to these SCAND recordings (default: every bag in datasets/scand/random_mdps)
#   FORCE=1        redo steps that already have a done-marker
set -euo pipefail
SCAND=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); ROOT=$(dirname "$SCAND"); cd "$SCAND"
VENVS=${VENVS:-$HOME/venvs}; GPU=${GPU:-0}
[ "$GPU" = "3" ] && { echo "GPU 3 is not allowed (it fell off the bus when overloaded); pick another GPU"; exit 1; }
export CUDA_VISIBLE_DEVICES=$GPU
DS=$ROOT/datasets/scand_stars_aligned; S2A=$DS/v1_stage2/stage2a; FC=$DS/v1_stage2_fc
LOGD=$SCAND/logs/reproduce; mkdir -p "$LOGD/done"

s1()   { ( source "$VENVS/scand-hst/bin/activate"; export PYTHONPATH=src:stage2; "$@" ); }            # torch / analyses env
tfenv(){ ( source stage2/env.sh; "$@" ); }                                                             # TensorFlow env (Hybrid, HST)
phalp(){ ( source "$VENVS/phalp/bin/activate"; export PYTHONPATH=src:$SCAND/third_party/4D-Humans PYOPENGL_PLATFORM=egl; "$@" ); }  # ViTDet-H + HMR 2.0
cpenv(){ ( source "$VENVS/centerpoint/bin/activate"; export PYTHONPATH=src; "$@" ); }               # VoxelNeXt LiDAR detector

step() {  # step NAME command...   runs once (done-marker), logs to logs/reproduce/NAME.log
  local name=$1; shift
  if [ -f "$LOGD/done/$name" ] && [ -z "${FORCE:-}" ]; then echo "[skip] $name"; return; fi
  echo "[run ] $name  ($(date +%T))"; "$@" > "$LOGD/$name.log" 2>&1 || { echo "[FAIL] $name  -> $LOGD/$name.log"; tail -5 "$LOGD/$name.log"; exit 1; }
  touch "$LOGD/done/$name"; echo "[ok  ] $name  ($(date +%T))"
}

recs() {  # recording numbers to process
  if [ -n "${RECS:-}" ]; then echo $RECS; return; fi
  ls "$ROOT/datasets/scand/random_mdps/" | sed -nE 's/.*_([0-9]+)\.bag$/\1/p' | sort -n | tr '\n' ' '
}
