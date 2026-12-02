#!/bin/bash
# Prefix-masked (online) hybrid on the 2A store (released trajectories), seeds 0..2, one at a time on ONE GPU; kills its own job by PID above LIMIT C.
cd "$(dirname "$0")/.."; GPU=${GPU:-1}; LIMIT=${LIMIT:-88}; COOL=${COOL:-55}; LOG=/tmp/abl_logs; B=$(cd ../datasets/scand_stars_aligned && pwd)
export S2_STORE=$B/v1_stage2/stage2_v1.npz S2_OUT=$B/v1_stage2/stage2a; source stage2/env.sh
temp() { nvidia-smi -i $GPU --query-gpu=temperature.gpu --format=csv,noheader,nounits; }
for seed in 0 1 2; do
  while [ $(temp) -gt $COOL ]; do sleep 10; done
  echo "$(date +%T) mp s$seed start ($(temp)C)" >> $LOG/mp_seq.log
  CUDA_VISIBLE_DEVICES=$GPU python ours/train_encoder.py --seed $seed --tag hybrid_release_mp --prefix-aug 0.7 > $LOG/mp_s$seed.log 2>&1 & P=$!
  while kill -0 $P 2>/dev/null; do t=$(temp); [ $t -gt $LIMIT ] && { kill $P; echo "$(date +%T) KILLED at ${t}C" >> $LOG/mp_seq.log; exit 1; }; sleep 5; done
  echo "$(date +%T) mp s$seed done" >> $LOG/mp_seq.log
done
