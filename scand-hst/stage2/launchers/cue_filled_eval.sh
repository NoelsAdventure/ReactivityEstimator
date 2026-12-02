#!/bin/bash
# Cue test on GAP-FILLED trajectories (cues stay masked where unobserved): embed the 2A cue encoders with real / masked / shuffled cues on the filled survey windows, then run cue_arch_all399.py in filled mode for seeds 0-2. Usage: bash stage2/launchers/cue_filled_eval.sh <space-separated tags, e.g. "ms mh msh">
cd /home/nail/Noel/social-nav/scand-hst; LOG=/tmp/abl_logs/cue_filled_eval.log; B=$(cd ../datasets/scand_stars_aligned && pwd); O=$B/v1_stage2/stage2a; A2=$B/v1_stage2/stage2_v1.npz
for t in $1; do for s in 0 1 2; do for m in none mask shuffle; do ( export PYTHONPATH=src; source stage2/env.sh; CUDA_VISIBLE_DEVICES=${GPUE:-1} S2_STORE=$A2 S2_OUT=$O CUE_MODE=$m SNS_DIR=sns_native_all_filled python stage2/abl_embed.py hybrid hybrid_release_${t}_s$s 2>&1 | grep -v -i "warn\|^20\|^I0\|^W0" | tail -1 ) >> $LOG 2>&1; done; done; done
source ~/venvs/scand-hst/bin/activate; export PYTHONPATH=src
for s in 0 1 2; do CUDA_VISIBLE_DEVICES=${GPUE:-1} python stage2/cue_arch_all399.py $s hybrid filled >> $LOG 2>&1; done
echo "$(date +%T) CUE_FILLED_DONE" >> $LOG
