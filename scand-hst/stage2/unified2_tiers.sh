#!/bin/bash
# Per-tier scores of the unified evaluation (run after unified_eval.sh): the same models scored on the people of each tier.
cd /home/nail/Noel/social-nav/scand-hst; LOG=/tmp/abl_logs/unified2_tiers.log; B=$(cd ../datasets/scand_stars_aligned && pwd); O=$B/v1_stage2f/stage2u2; SF=$B/v1_stage2f_filled/stage2_v1.npz
source ~/venvs/scand-hst/bin/activate; export PYTHONPATH=src
fam='{"STARS unified":["stars_fus_m","sns_native_all_filled",[0,1,2]],"hybrid unified filled":["hybrid_fus_m","sns_native_all_filled",[0,1,2]],"hybrid unified masked":["hybrid_fus_m","sns_native_all",[0,1,2]]}'
for t in cone_fused camera_only native_only; do S2_OUT=$O S2_STORE=$SF SUBSET_FROM=/tmp/tier2_$t.csv ALL399_OUT=unified2_tier_$t.json CUDA_VISIBLE_DEVICES=${GPUE:-1} python stage2/all399_eval.py "$fam" >> $LOG 2>&1; done
echo "$(date +%T) UNIFIED2_TIERS_DONE" >> $LOG
