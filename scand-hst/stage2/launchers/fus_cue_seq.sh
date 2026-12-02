#!/bin/bash
# Hybrid cue encoders on the FUSED store (v1_stage2f, masked), one job at a time on GPU $GPU: lines "seed tag flags" from file $1. Waits until the GPU is below START C, kills its own job above LIMIT C.
cd "$(dirname "$0")/../.."; GPU=${GPU:-0}; LIMIT=${LIMIT:-92}; START=${START:-78}; LOG=/tmp/abl_logs; B=$(cd ../datasets/scand_stars_aligned && pwd)
export S2_STORE=$B/v1_stage2f/stage2_v1.npz S2_OUT=$B/v1_stage2f/stage2f PYTHONPATH=src
temp() { nvidia-smi -i $GPU --query-gpu=temperature.gpu --format=csv,noheader,nounits; }
while read -r seed tag rest; do
  [ -z "$seed" ] && continue
  while [ $(temp) -gt $START ]; do sleep 15; done
  echo "$(date +%T) start $tag s$seed ($(temp)C)" >> $LOG/fuscue_gpu$GPU.log
  ( source stage2/env.sh; CUDA_VISIBLE_DEVICES=$GPU exec python ours/train_encoder.py --seed $seed --tag $tag $rest ) > $LOG/${tag}_s$seed.log 2>&1 & P=$!
  while kill -0 $P 2>/dev/null; do t=$(temp); [ $t -gt $LIMIT ] && { kill $P; echo "$(date +%T) KILLED $tag s$seed at ${t}C" >> $LOG/fuscue_gpu$GPU.log; exit 1; }; sleep 5; done
  echo "$(date +%T) done $tag s$seed" >> $LOG/fuscue_gpu$GPU.log
done < "$1"
