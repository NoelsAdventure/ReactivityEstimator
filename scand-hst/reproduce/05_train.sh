#!/bin/bash
# Step 5: train every encoder in the main comparison (one GPU job at a time; each writes best weights + latents.npz + run.json into its run folder).
#   Ours (Hybrid, TF)              ours/train_encoder.py  --tag hybrid_release_m  seeds 0 1 2   -> v1_stage2/stage2a/hybrid_release_m_s{0,1,2}
#   STARS retrained (torch)        stage2/stars_run.py    --tag stars_release_m   seeds 0 1 2   -> v1_stage2/stage2a/stars_release_m_s{0,1,2}
#   STARS + HST forecast           stars_run.py on the forecast store (T=32)      seed 0        -> v1_stage2_fc/stage2a/stars_fc_s0
#   Hybrid + HST forecast          train_encoder.py on the forecast store (T=32)  seed 0        -> v1_stage2_fc/stage2a/hybrid_fc_s0
#   Multi-Transmotion fine-tune    scand_hst.mt.finetune --mode traj_only / pose_local, seed 0 -> models/mt_ft/{traj_only_s0,pose_local_s0}
# "+ visual cues" variants need no training: the 12 cue features are appended to these latents at the classifier (ours/cues.py).
# Skip this step with get_checkpoints.sh (downloads our trained checkpoints and latents). SEEDS="0" for a single seed.
source "$(dirname "$0")/_common.sh"
SEEDS=${SEEDS:-0 1 2}
for s in $SEEDS; do step "train_ours_s$s"  tfenv python ours/train_encoder.py --seed "$s" --tag hybrid_release_m; done
for s in $SEEDS; do step "train_stars_s$s" s1 python stage2/stars_run.py --seed "$s" --gpu 0 --tag stars_release_m; done
FCENV=(env S2_STORE="$FC/stage2_v1.npz" S2_OUT="$FC/stage2a" S2_T=32)
step train_stars_fc_s0  s1    "${FCENV[@]}" python stage2/stars_run.py --seed 0 --gpu 0 --tag stars_fc
step train_hybrid_fc_s0 tfenv "${FCENV[@]}" python ours/train_encoder.py --seed 0 --tag hybrid_fc
step train_mt_traj_s0   s1 python -m scand_hst.mt.finetune --mode traj_only --seed 0
step train_mt_pose_s0   s1 python -m scand_hst.mt.finetune --mode pose_local --seed 0
echo "Training done. Next: bash scand-hst/reproduce/06_embed.sh"
