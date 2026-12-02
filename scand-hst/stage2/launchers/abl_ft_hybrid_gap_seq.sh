#!/bin/bash
# hybrid fine-tune seeds 0..2, one at a time on one GPU, cool-down between, kills by PID above LIMIT C
cd "$(dirname "$0")/../.."; GPU=${GPU:-1}; LIMIT=${LIMIT:-88}; LOG=/tmp/abl_logs; B=$(cd ../datasets/scand_stars_aligned && pwd)
export S2_STORE=$B/v1_stage2b/stage2_v1.npz S2_OUT=$B/v1_stage2b/stage2b; source stage2/env.sh
temp() { nvidia-smi -i $GPU --query-gpu=temperature.gpu --format=csv,noheader,nounits; }
for seed in 0 1 2; do
  while [ $(temp) -gt 55 ]; do sleep 15; done
  echo "$(date +%T) start hybrid ft s$seed ($(temp)C)" >> $LOG/ft_hybrid_gap.log
  CUDA_VISIBLE_DEVICES=$GPU python stage2/abl_finetune_hybrid.py --seed $seed --extra sns_lidar_gap > $LOG/hybrid_ftgap_s$seed.log 2>&1 & P=$!
  while kill -0 $P 2>/dev/null; do t=$(temp); [ $t -gt $LIMIT ] && { kill $P; echo "$(date +%T) KILLED at ${t}C" >> $LOG/ft_hybrid_gap.log; exit 1; }; sleep 5; done
  echo "$(date +%T) done hybrid ft s$seed" >> $LOG/ft_hybrid_gap.log
done
