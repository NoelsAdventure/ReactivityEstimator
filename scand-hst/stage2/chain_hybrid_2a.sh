#!/bin/bash
# After the prefix-masked runs finish, train the missing 2A hybrid baseline seeds 1 and 2 (released trajectories) on the same GPU, one at a time.
cd "$(dirname "$0")/.."; GPU=${GPU:-1}; LIMIT=${LIMIT:-88}; LOG=/tmp/abl_logs; B=$(cd ../datasets/scand_stars_aligned && pwd)
while pgrep -f abl_mp_seq.sh >/dev/null; do sleep 15; done
export S2_STORE=$B/v1_stage2/stage2_v1.npz S2_OUT=$B/v1_stage2/stage2a; source stage2/env.sh
temp() { nvidia-smi -i $GPU --query-gpu=temperature.gpu --format=csv,noheader,nounits; }
for seed in 1 2; do
  while [ $(temp) -gt 55 ]; do sleep 10; done
  echo "$(date +%T) hybrid2a s$seed start ($(temp)C)" >> $LOG/hyb2a.log
  CUDA_VISIBLE_DEVICES=$GPU python ours/train_encoder.py --seed $seed --tag hybrid_release_m > $LOG/hyb2a_s$seed.log 2>&1 & P=$!
  while kill -0 $P 2>/dev/null; do t=$(temp); [ $t -gt $LIMIT ] && { kill $P; echo "$(date +%T) KILLED at ${t}C" >> $LOG/hyb2a.log; exit 1; }; sleep 5; done
  echo "$(date +%T) hybrid2a s$seed done" >> $LOG/hyb2a.log
done
