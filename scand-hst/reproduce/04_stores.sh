#!/bin/bash
# Step 4: training / evaluation stores.
#   Stage 2 store (all STARS episodes, timing from SCAND odometry)       -> v1_stage2/stage2_v1.npz (+ norm_*.json, episodes.parquet)
#   released-window BlazePose cues                                       -> v1_stage2/cues_released.npz
#   HST 4 s forecast appended to every person (GPU)                      -> v1_stage2_fc/stage2_v1.npz   (STARS / Hybrid + HST forecast)
#   Multi-Transmotion windows (dense train + val) and behaviour set      -> v1_mt_vit_train_dense/, v1_mt_vit/{windows,behaviour_windows}.npz
#   timeline windows (survey clips followed over time)                   -> v1_stage2/timeline/, stage2a/timeline_{filled,extra}/
source "$(dirname "$0")/_common.sh"
step stage2_store   s1 python -m scand_hst.stage2_data
step released_cues  s1 env CUE_DIR=v1_stage2 python stage2/cue_features.py
hst_fc() { mkdir -p "$FC"; cd "$ROOT/human-scene-transformer"; PYTHONPATH=$PWD:$SCAND/stage2 python "$SCAND/stage2/hst_forecast_store.py"; }
step hst_forecast   tfenv hst_fc
step fc_store       tfenv python stage2/hst_forecast_assemble.py
step mt_windows_val   s1 python -m scand_hst.mt.build_windows_vit
step mt_windows_train s1 python -m scand_hst.mt.build_windows_vit --out "$DS/v1_mt_vit_train_dense" --stride-s 0.2 --only-split train
step mt_behaviour     s1 python -m scand_hst.mt.behaviour_windows
boxlink() { mkdir -p "$DS/v1_stage2b/stage2b"; cp -n reproduce/frozen/sns_box_link.csv "$DS/v1_stage2b/stage2b/"; }   # frozen file, see reproduce/frozen/README.md
step box_links        boxlink
step timeline_link    s1 python stage2/timeline_link.py
step timeline_windows s1 python stage2/timeline_windows.py
step timeline_extra   s1 python stage2/timeline/timeline_extra.py
echo "Stores done. Next: bash scand-hst/reproduce/05_train.sh   (or get_checkpoints.sh to use our trained models)"
