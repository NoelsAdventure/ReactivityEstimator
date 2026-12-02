#!/bin/bash
# Re-run only the cue test of the fused evaluation (the embeddings are done).
cd /home/nail/Noel/social-nav/scand-hst; LOG=/tmp/abl_logs/fused_cue_arch.log; B=$(cd ../datasets/scand_stars_aligned && pwd); O=$B/v1_stage2f/stage2f; SF=$B/v1_stage2f_filled/stage2_v1.npz
source ~/venvs/scand-hst/bin/activate; export PYTHONPATH=src
for s in 0 1 2; do S2_OUT=$O S2_STORE=$SF CUE_REL=$B/v1_stage2f/cues_released.npz RUN_PREFIX=fus CUDA_VISIBLE_DEVICES=3 python stage2/cue_arch_all399.py $s hybrid filled >> $LOG 2>&1; done
echo "$(date +%T) FUSED_CUE_DONE" >> $LOG
