#!/bin/bash
# Hybrid (TF) ablation runs, strictly one at a time on one GPU, cool-down between jobs, kills its own job (by PID) above LIMIT C.
cd "$(dirname "$0")/../.."; # wait for the orphaned seed-0 run on GPU2 (kill it by PID if that GPU exceeds 90 C)
while kill -0 533206 2>/dev/null; do t2=$(nvidia-smi -i 2 --query-gpu=temperature.gpu --format=csv,noheader,nounits); [ $t2 -gt 90 ] && { kill 533206; echo "$(date +%T) KILLED seed0 at ${t2}C" >> /tmp/abl_logs/sw_hybrid.log; }; sleep 5; done; GPU=${GPU:-0}; LIMIT=${LIMIT:-80}; LOG=/tmp/abl_logs; B=$(cd ../datasets/scand_stars_aligned && pwd)
export S2_STORE=$B/v1_stage2b/stage2_v1.npz S2_OUT=$B/v1_stage2b/stage2b; source stage2/env.sh
temp() { nvidia-smi -i $GPU --query-gpu=temperature.gpu --format=csv,noheader,nounits; }
while read -r seed tag rest; do
  while [ $(temp) -gt 55 ]; do sleep 15; done
  echo "$(date +%T) start $tag ($(temp)C)" >> $LOG/sw_hybrid.log
  CUDA_VISIBLE_DEVICES=$GPU python ours/train_encoder.py --seed $seed --tag $tag $rest > $LOG/${tag}_s$seed.log 2>&1 & P=$!
  while kill -0 $P 2>/dev/null; do
    t=$(temp); [ $t -gt $LIMIT ] && { kill $P; echo "$(date +%T) KILLED $tag at ${t}C" >> $LOG/sw_hybrid.log; exit 1; }; sleep 5; done
  echo "$(date +%T) done $tag" >> $LOG/sw_hybrid.log
done <<'JOBS'
1 hybrid_lidar_sw --short-window 0.5
2 hybrid_lidar_sw --short-window 0.5
JOBS
