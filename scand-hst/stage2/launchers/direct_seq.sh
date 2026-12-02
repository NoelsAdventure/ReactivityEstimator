#!/bin/bash
# No-latent supervised runs (direct_clf.py), one job at a time on GPU $GPU: lines "seed cues init direction" from file $1. Waits until the GPU is below START C, kills its own job above LIMIT C.
cd "$(dirname "$0")/../.."; GPU=${GPU:-0}; LIMIT=${LIMIT:-92}; START=${START:-78}; LOG=/tmp/abl_logs
export S2_STORE=$(cd ../datasets/scand_stars_aligned && pwd)/v1_stage2/stage2_v1.npz S2_OUT=$(cd ../datasets/scand_stars_aligned && pwd)/v1_stage2/stage2a PYTHONPATH=src
temp() { nvidia-smi -i $GPU --query-gpu=temperature.gpu --format=csv,noheader,nounits; }
while read -r seed cues init direction; do
  [ -z "$seed" ] && continue
  while [ $(temp) -gt $START ]; do sleep 15; done
  echo "$(date +%T) start direct $cues $init $direction s$seed ($(temp)C)" >> $LOG/direct_gpu$GPU.log
  ( source stage2/env.sh; CUDA_VISIBLE_DEVICES=$GPU exec python stage2/direct_clf.py --seed $seed --cues $cues --init $init --direction $direction ) > $LOG/direct_${cues}_${init}_${direction}_s$seed.log 2>&1 & P=$!
  while kill -0 $P 2>/dev/null; do t=$(temp); [ $t -gt $LIMIT ] && { kill $P; echo "$(date +%T) KILLED direct $cues $init $direction s$seed at ${t}C" >> $LOG/direct_gpu$GPU.log; exit 1; }; sleep 5; done
  echo "$(date +%T) done direct $cues $init $direction s$seed" >> $LOG/direct_gpu$GPU.log
done < "$1"
