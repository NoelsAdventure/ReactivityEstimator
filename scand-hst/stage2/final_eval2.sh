#!/bin/bash
# Re-run of final_eval_seq.sh after two fixes: PYTHONPATH set before env.sh (HST import) and STARS run dirs linked into the survey-window folders. Skips cue seed 2 and the native comparison (already done).
cd /home/nail/Noel/social-nav/scand-hst; LOG=/tmp/abl_logs/final_eval2.log; B=$(cd ../datasets/scand_stars_aligned && pwd)
emb_h() { ( export PYTHONPATH=src; source stage2/env.sh; CUDA_VISIBLE_DEVICES=1 S2_STORE=$1 S2_OUT=$2 CUE_MODE=none SNS_DIR=$4 python stage2/abl_embed.py hybrid $3 2>&1 | grep -v -i "warn\|^20\|^I0\|^W0" | tail -1 ) >> $LOG 2>&1; }
emb_s() { ( source ~/venvs/scand-hst/bin/activate; export PYTHONPATH=src; CUDA_VISIBLE_DEVICES=1 S2_STORE=$1 S2_OUT=$2 SNS_DIR=sns_native_all_filled python stage2/abl_embed.py stars $3 2>&1 | grep -v -i warn | tail -1 ) >> $LOG 2>&1; }
for tag in cam:v1_stage2c fus:v1_stage2f; do k=${tag%%:*}; d=${tag##*:}; S=$B/$d/stage2_v1.npz; SF=$B/${d}_filled/stage2_v1.npz; O=$B/$d/stage2${d: -1}
  for s in 0 1 2; do emb_h $S $O hybrid_${k}_m_s$s sns_native_all; emb_s $SF $O stars_${k}_m_s$s; done; done
source ~/venvs/scand-hst/bin/activate; export PYTHONPATH=src
fam() { echo "{\"hybrid $1\":[\"hybrid_$2_m\",\"sns_native_all\",[0,1,2]],\"STARS $1\":[\"stars_$2_m\",\"sns_native_all_filled\",[0,1,2]]}"; }
for k in cam:v1_stage2c fus:v1_stage2f; do t=${k%%:*}; d=${k##*:}; O=$B/$d/stage2${d: -1}; SF=$B/${d}_filled/stage2_v1.npz
  S2_OUT=$O S2_STORE=$SF ALL399_OUT=${t}_full.json CUDA_VISIBLE_DEVICES=1 python stage2/all399_eval.py "$(fam $t $t)" >> $LOG 2>&1
  S2_OUT=$O S2_STORE=$SF SUBSET_FROM=/tmp/common_people.csv ALL399_OUT=${t}_common.json CUDA_VISIBLE_DEVICES=1 python stage2/all399_eval.py "$(fam $t $t)" >> $LOG 2>&1; done
echo "$(date +%T) FINAL_EVAL2_DONE" >> $LOG
