#!/bin/bash
# After the masked-STARS runs finish: embed the masked survey windows, score on all 399 (both directions) and run the cue-features arm with the mask-out and shuffle tests.
cd /home/nail/Noel/social-nav/scand-hst; LOG=/tmp/abl_logs/starsma_eval.log; B=$(cd ../datasets/scand_stars_aligned && pwd); O=$B/v1_stage2/stage2a
until [ -f $O/stars_release_ma_s0/run.json ] && [ -f $O/stars_release_ma_s1/run.json ] && [ -f $O/stars_release_ma_s2/run.json ]; do sleep 60; done
source ~/venvs/scand-hst/bin/activate; export PYTHONPATH=src
for s in 0 1 2; do CUDA_VISIBLE_DEVICES=2 SNS_DIR=sns_native_all python stage2/abl_embed.py stars stars_release_ma_s$s 2>&1 | grep -v -i warn | tail -1 >> $LOG; done
ALL399_OUT=starsma_all399.json CUDA_VISIBLE_DEVICES=2 python stage2/all399_eval.py '{"STARS masked":["stars_release_ma","sns_native_all",[0,1,2]]}' >> $LOG 2>&1
for s in 0 1 2; do CUDA_VISIBLE_DEVICES=2 python stage2/cue_arch_all399.py $s starsma >> $LOG 2>&1; done
echo "$(date +%T) STARSMA_EVAL_DONE" >> $LOG
