#!/bin/bash
# Fused (camera + LiDAR Kalman) version of the Summary: after the fused cue encoders (hybrid_fus_msh, hybrid_fus_mshcd, 3 seeds) are trained, embed them and the trajectory-only fused hybrid on the fused survey windows (202 people, gap-filled) with real / masked / shuffled cues, then run the cue test and the STARS fused row.
cd /home/nail/Noel/social-nav/scand-hst; LOG=/tmp/abl_logs/fused_summary_eval.log; B=$(cd ../datasets/scand_stars_aligned && pwd); O=$B/v1_stage2f/stage2f; SF=$B/v1_stage2f_filled/stage2_v1.npz; S=$B/v1_stage2f/stage2_v1.npz
ready() { for r in "$@"; do [ -f $O/$r/run.json ] || return 1; done; return 0; }
R=(); for t in msh mshcd; do for s in 0 1 2; do R+=(hybrid_fus_${t}_s$s); done; done
until ready "${R[@]}"; do sleep 60; done
echo "$(date +%T) fused cue encoders done, embedding" >> $LOG
emb() { ( export PYTHONPATH=src; source stage2/env.sh; CUDA_VISIBLE_DEVICES=${GPUE:-1} S2_STORE=$S S2_OUT=$O CUE_MODE=$2 SNS_DIR=sns_native_all_filled python stage2/abl_embed.py hybrid $1 2>&1 | grep -v -i "warn\|^20\|^I0\|^W0" | tail -1 ) >> $LOG 2>&1; }
for r in "${R[@]}"; do for m in none mask shuffle; do emb $r $m; done; done
for s in 0 1 2; do emb hybrid_fus_m_s$s none; done
source ~/venvs/scand-hst/bin/activate; export PYTHONPATH=src
for s in 0 1 2; do S2_OUT=$O S2_STORE=$SF CUE_REL=$B/v1_stage2f/cues_released.npz RUN_PREFIX=fus CUDA_VISIBLE_DEVICES=${GPUE:-1} python stage2/cue_arch_all399.py $s hybrid filled >> $LOG 2>&1; done
echo "$(date +%T) FUSED_SUMMARY_EVAL_DONE" >> $LOG
