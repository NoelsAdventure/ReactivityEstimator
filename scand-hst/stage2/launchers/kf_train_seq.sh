#!/bin/bash
# Retrain the baselines on the Kalman-trajectory store (v1_stage2k), seeds 0..2, one job at a time on ONE GPU with cool-down; kills its own job by PID above LIMIT C.
# Usage: FW=stars|hybrid GPU=1 bash stage2/launchers/kf_train_seq.sh
cd "$(dirname "$0")/../.."; FW=${FW:?}; GPU=${GPU:?}; LIMIT=${LIMIT:-88}; COOL=${COOL:-55}; LOG=/tmp/abl_logs; B=$(cd ../datasets/scand_stars_aligned && pwd)
export S2_STORE=$B/v1_stage2k/stage2_v1.npz S2_OUT=$B/v1_stage2k/stage2k
temp() { nvidia-smi -i $GPU --query-gpu=temperature.gpu --format=csv,noheader,nounits; }
for seed in 0 1 2; do
  while [ $(temp) -gt $COOL ]; do sleep 10; done
  echo "$(date +%T) $FW s$seed start ($(temp)C)" >> $LOG/kf_train_$FW.log
  if [ $FW = stars ]; then source ~/venvs/scand-hst/bin/activate; python stage2/stars_run.py --seed $seed --gpu $GPU --tag stars_lidar_m > $LOG/kf_stars_s$seed.log 2>&1 & P=$!
  else source stage2/env.sh; CUDA_VISIBLE_DEVICES=$GPU python ours/train_encoder.py --seed $seed --tag hybrid_lidar_m > $LOG/kf_hybrid_s$seed.log 2>&1 & P=$!; fi
  while kill -0 $P 2>/dev/null; do t=$(temp); [ $t -gt $LIMIT ] && { kill $P; echo "$(date +%T) $FW KILLED at ${t}C" >> $LOG/kf_train_$FW.log; exit 1; }; sleep 5; done
  echo "$(date +%T) $FW s$seed done" >> $LOG/kf_train_$FW.log
done
