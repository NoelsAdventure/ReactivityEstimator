#!/bin/bash
# Scoring only (embeddings exist): own-camera and fused encoders, on all their people and on the common people.
cd /home/nail/Noel/social-nav/scand-hst; LOG=/tmp/abl_logs/final_eval3.log; B=$(cd ../datasets/scand_stars_aligned && pwd)
source ~/venvs/scand-hst/bin/activate; export PYTHONPATH=src
fam() { echo "{\"hybrid $1\":[\"hybrid_$2_m\",\"sns_native_all\",[0,1,2]],\"STARS $1\":[\"stars_$2_m\",\"sns_native_all_filled\",[0,1,2]]}"; }
for k in cam:v1_stage2c fus:v1_stage2f; do t=${k%%:*}; d=${k##*:}; O=$B/$d/stage2${d: -1}; SF=$B/${d}_filled/stage2_v1.npz
  S2_OUT=$O S2_STORE=$SF ALL399_OUT=${t}_full.json CUDA_VISIBLE_DEVICES=1 python stage2/all399_eval.py "$(fam $t $t)" >> $LOG 2>&1
  S2_OUT=$O S2_STORE=$SF SUBSET_FROM=/tmp/common_people.csv ALL399_OUT=${t}_common.json CUDA_VISIBLE_DEVICES=1 python stage2/all399_eval.py "$(fam $t $t)" >> $LOG 2>&1; done
echo "$(date +%T) FINAL_EVAL3_DONE" >> $LOG
