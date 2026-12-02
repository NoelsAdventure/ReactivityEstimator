#!/bin/bash
# Fine-tune jobs from a job file (one job per line: "<seed> <direction> <from-tag> <out-tag> [flags]"), one at a time on ONE GPU. Starts when the GPU is below COOL C, kills its own job by PID above LIMIT C.
# Usage: GPU=2 JOBS=/tmp/jobs.txt bash stage2/launchers/abl_ft_jobs.sh
cd "$(dirname "$0")/../.."; GPU=${GPU:-2}; LIMIT=${LIMIT:-88}; COOL=${COOL:-65}; LOG=/tmp/abl_logs; B=$(cd ../datasets/scand_stars_aligned && pwd)
if [ "${STAGE:-b}" = "k" ]; then export S2_STORE=$B/v1_stage2k/stage2_v1.npz S2_OUT=$B/v1_stage2k/stage2k; else export S2_STORE=$B/v1_stage2b/stage2_v1.npz S2_OUT=$B/v1_stage2b/stage2b; fi; source stage2/env.sh
temp() { nvidia-smi -i $GPU --query-gpu=temperature.gpu --format=csv,noheader,nounits; }
while read -r seed dir src out flags; do
  [ -z "$seed" ] && continue
  while [ $(temp) -gt $COOL ]; do sleep 10; done
  echo "$(date +%T) gpu$GPU start $out $dir s$seed ($(temp)C)" >> $LOG/ft_jobs_gpu$GPU.log
  CUDA_VISIBLE_DEVICES=$GPU python stage2/abl_finetune_hybrid.py --seed $seed --direction $dir --from $src --out-tag $out $flags > $LOG/ft_${out}_${dir}_s$seed.log 2>&1 & P=$!
  while kill -0 $P 2>/dev/null; do t=$(temp); [ $t -gt $LIMIT ] && { kill $P; echo "$(date +%T) gpu$GPU KILLED at ${t}C" >> $LOG/ft_jobs_gpu$GPU.log; exit 1; }; sleep 5; done
  echo "$(date +%T) gpu$GPU done $out $dir s$seed" >> $LOG/ft_jobs_gpu$GPU.log
done < "$JOBS"
