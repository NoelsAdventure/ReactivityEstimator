#!/bin/bash
# STARS 2A (released trajectories) seeds 1 and 2, one at a time on one GPU, kills its own job by PID above LIMIT C.
cd "$(dirname "$0")/.."; GPU=${GPU:-0}; LIMIT=${LIMIT:-88}; LOG=/tmp/abl_logs; B=$(cd ../datasets/scand_stars_aligned && pwd)
export S2_STORE=$B/v1_stage2/stage2_v1.npz S2_OUT=$B/v1_stage2/stage2a; source ~/venvs/scand-hst/bin/activate
temp() { nvidia-smi -i $GPU --query-gpu=temperature.gpu --format=csv,noheader,nounits; }
for seed in 1 2; do
  while [ $(temp) -gt 55 ]; do sleep 10; done
  echo "$(date +%T) stars2a s$seed start ($(temp)C)" >> $LOG/stars2a.log
  python stage2/stars_run.py --seed $seed --gpu $GPU --tag stars_release_m > $LOG/stars2a_s$seed.log 2>&1 & P=$!
  while kill -0 $P 2>/dev/null; do t=$(temp); [ $t -gt $LIMIT ] && { kill $P; echo "$(date +%T) KILLED at ${t}C" >> $LOG/stars2a.log; exit 1; }; sleep 5; done
  echo "$(date +%T) stars2a s$seed done" >> $LOG/stars2a.log
done
