#!/bin/bash
# STARS short-window runs, one at a time on one GPU with cool-down; kills its own job by PID above LIMIT C.
cd "$(dirname "$0")/../.."; GPU=${GPU:-1}; LIMIT=${LIMIT:-88}; LOG=/tmp/abl_logs; B=$(cd ../datasets/scand_stars_aligned && pwd)
export S2_STORE=$B/v1_stage2b/stage2_v1.npz S2_OUT=$B/v1_stage2b/stage2b; source ~/venvs/scand-hst/bin/activate
temp() { nvidia-smi -i $GPU --query-gpu=temperature.gpu --format=csv,noheader,nounits; }
for seed in 0 1 2; do
  while [ $(temp) -gt 55 ]; do sleep 15; done
  echo "$(date +%T) start stars_lidar_sw s$seed ($(temp)C)" >> $LOG/sw_stars.log
  python stage2/stars_run.py --seed $seed --gpu $GPU --tag stars_lidar_sw --short-window 0.5 > $LOG/stars_lidar_sw_s$seed.log 2>&1 & P=$!
  while kill -0 $P 2>/dev/null; do t=$(temp); [ $t -gt $LIMIT ] && { kill $P; echo "$(date +%T) KILLED at ${t}C" >> $LOG/sw_stars.log; exit 1; }; sleep 5; done
  echo "$(date +%T) done stars_lidar_sw s$seed" >> $LOG/sw_stars.log
done
