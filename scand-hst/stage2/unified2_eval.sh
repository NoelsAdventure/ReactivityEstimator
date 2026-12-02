#!/bin/bash
# Unified (best available trajectory per person, all 399 survey people): embed the fused-trained encoders on the unified windows, then run the trajectory-only comparison, the cue test (filled windows) and the per-tier scores.
cd /home/nail/Noel/social-nav/scand-hst; LOG=/tmp/abl_logs/unified2_eval.log; B=$(cd ../datasets/scand_stars_aligned && pwd); O=$B/v1_stage2f/stage2u2; SF=$B/v1_stage2f_filled/stage2_v1.npz; S=$B/v1_stage2f/stage2_v1.npz; G=${GPUE:-1}
emb_h() { ( export PYTHONPATH=src; source stage2/env.sh; CUDA_VISIBLE_DEVICES=$G S2_STORE=$S S2_OUT=$O CUE_MODE=$2 SNS_DIR=$3 python stage2/abl_embed.py hybrid $1 2>&1 | grep -v -i "warn\|^20\|^I0\|^W0\|inputs=" | tail -1 ) >> $LOG 2>&1; }
emb_s() { ( source ~/venvs/scand-hst/bin/activate; export PYTHONPATH=src; CUDA_VISIBLE_DEVICES=$G S2_STORE=$SF S2_OUT=$O SNS_DIR=sns_native_all_filled python stage2/abl_embed.py stars $1 2>&1 | grep -v -i warn | tail -1 ) >> $LOG 2>&1; }
for s in 0 1 2; do emb_h hybrid_fus_m_s$s none sns_native_all_filled; emb_h hybrid_fus_m_s$s none sns_native_all; emb_s stars_fus_m_s$s; for m in none mask shuffle; do emb_h hybrid_fus_msh_s$s $m sns_native_all_filled; done; done
source ~/venvs/scand-hst/bin/activate; export PYTHONPATH=src
fam='{"STARS unified":["stars_fus_m","sns_native_all_filled",[0,1,2]],"hybrid unified filled":["hybrid_fus_m","sns_native_all_filled",[0,1,2]],"hybrid unified masked":["hybrid_fus_m","sns_native_all",[0,1,2]]}'
S2_OUT=$O S2_STORE=$SF ALL399_OUT=unified2_all.json CUDA_VISIBLE_DEVICES=$G python stage2/all399_eval.py "$fam" >> $LOG 2>&1
for t in cone_fused camera_only native_only; do S2_OUT=$O S2_STORE=$SF SUBSET_FROM=/tmp/tier2_${t//_/ }.csv ALL399_OUT=unified2_tier_$t.json CUDA_VISIBLE_DEVICES=$G python stage2/all399_eval.py "$fam" >> $LOG 2>&1; done
for s in 0 1 2; do S2_OUT=$O S2_STORE=$SF CUE_REL=$B/v1_stage2f/cues_released.npz RUN_PREFIX=fus CUDA_VISIBLE_DEVICES=$G python stage2/cue_arch_all399.py $s hybrid filled >> $LOG 2>&1; done
echo "$(date +%T) UNIFIED2_EVAL_DONE" >> $LOG
