#!/bin/bash
# 2A (released-trajectory) runs, one job at a time on GPU $GPU: lines "framework seed tag [flags]" from file $1 (hybrid = TensorFlow, stars = torch). Waits until the GPU is below START C, kills its own job above LIMIT C.
cd "$(dirname "$0")/../.."; GPU=${GPU:-0}; LIMIT=${LIMIT:-92}; START=${START:-78}; LOG=/tmp/abl_logs; B=$(cd ../datasets/scand_stars_aligned && pwd)
export S2_STORE=$B/v1_stage2/stage2_v1.npz S2_OUT=$B/v1_stage2/stage2a PYTHONPATH=src
temp() { nvidia-smi -i $GPU --query-gpu=temperature.gpu --format=csv,noheader,nounits; }
while read -r fw seed tag rest; do
  [ -z "$fw" ] && continue
  while [ $(temp) -gt $START ]; do sleep 15; done
  echo "$(date +%T) start $tag s$seed ($(temp)C)" >> $LOG/abl2a_gpu$GPU.log
  if [ $fw = hybrid ]; then ( source stage2/env.sh; CUDA_VISIBLE_DEVICES=$GPU exec python ours/train_encoder.py --seed $seed --tag $tag $rest ) > $LOG/${tag}_s$seed.log 2>&1 & P=$!
  else ( source ~/venvs/scand-hst/bin/activate; exec python stage2/stars_run.py --seed $seed --gpu $GPU --tag $tag $rest ) > $LOG/${tag}_s$seed.log 2>&1 & P=$!; fi
  while kill -0 $P 2>/dev/null; do t=$(temp); [ $t -gt $LIMIT ] && { kill $P; echo "$(date +%T) KILLED $tag s$seed at ${t}C" >> $LOG/abl2a_gpu$GPU.log; exit 1; }; sleep 5; done
  echo "$(date +%T) done $tag s$seed" >> $LOG/abl2a_gpu$GPU.log
done < "$1"
