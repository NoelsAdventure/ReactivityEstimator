#!/bin/bash
# Hybrid cue encoders on the 2A (released-trajectory) store, one job at a time on GPU $GPU; cool-down below 55 C before each start; kills its own job (by PID) above LIMIT C.
# Jobs are read from the file $1: "seed tag flags...". Usage: GPU=0 bash stage2/launchers/cue2a_seq.sh jobs.txt
cd "$(dirname "$0")/../.."; GPU=${GPU:-0}; LIMIT=${LIMIT:-82}; LOG=/tmp/abl_logs; B=$(cd ../datasets/scand_stars_aligned && pwd)
export S2_STORE=$B/v1_stage2/stage2_v1.npz S2_OUT=$B/v1_stage2/stage2a; source stage2/env.sh
temp() { nvidia-smi -i $GPU --query-gpu=temperature.gpu --format=csv,noheader,nounits; }
while read -r seed tag rest; do
  [ -z "$seed" ] && continue
  while [ $(temp) -gt ${START:-55} ]; do sleep 15; done
  echo "$(date +%T) start $tag s$seed ($(temp)C)" >> $LOG/cue2a_gpu$GPU.log
  CUDA_VISIBLE_DEVICES=$GPU python ours/train_encoder.py --seed $seed --tag $tag $rest > $LOG/${tag}_s$seed.log 2>&1 & P=$!
  while kill -0 $P 2>/dev/null; do t=$(temp); [ $t -gt $LIMIT ] && { kill $P; echo "$(date +%T) KILLED $tag s$seed at ${t}C" >> $LOG/cue2a_gpu$GPU.log; exit 1; }; sleep 5; done
  echo "$(date +%T) done $tag s$seed" >> $LOG/cue2a_gpu$GPU.log
done < "$1"
