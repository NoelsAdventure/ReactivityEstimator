#!/bin/bash
# Hybrid (TF) ablation runs, strictly one at a time on one GPU, cool-down between jobs, kills its own job (by PID) above LIMIT C.
cd "$(dirname "$0")/../.."; GPU=${GPU:-0}; LIMIT=${LIMIT:-80}; LOG=/tmp/abl_logs; B=$(cd ../datasets/scand_stars_aligned && pwd)
export S2_STORE=$B/v1_stage2b/stage2_v1.npz S2_OUT=$B/v1_stage2b/stage2b; source stage2/env.sh
temp() { nvidia-smi -i $GPU --query-gpu=temperature.gpu --format=csv,noheader,nounits; }
while read -r seed tag rest; do
  while [ $(temp) -gt 55 ]; do sleep 15; done
  echo "$(date +%T) start $tag ($(temp)C)" >> $LOG/hseq.log
  CUDA_VISIBLE_DEVICES=$GPU python ours/train_encoder.py --seed $seed --tag $tag $rest > $LOG/${tag}_s$seed.log 2>&1 & P=$!
  while kill -0 $P 2>/dev/null; do
    t=$(temp); [ $t -gt $LIMIT ] && { kill $P; echo "$(date +%T) KILLED $tag at ${t}C" >> $LOG/hseq.log; exit 1; }; sleep 5; done
  echo "$(date +%T) done $tag" >> $LOG/hseq.log
done <<'JOBS'
0 hybrid_lidar_msc --skeleton --cue-aux 1.0
1 hybrid_lidar_msc --skeleton --cue-aux 1.0
2 hybrid_lidar_msc --skeleton --cue-aux 1.0
0 hybrid_lidar_mc --cue-aux 1.0
1 hybrid_lidar_mc --cue-aux 1.0
2 hybrid_lidar_mc --cue-aux 1.0
JOBS
