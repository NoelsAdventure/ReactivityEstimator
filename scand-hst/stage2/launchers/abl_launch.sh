#!/bin/bash
# Stage 2 ablation encoder trainings, gentle ramp-up (see memory feedback-gpu-ramp-up): ONE job per GPU, staggered
# starts, a watchdog that logs temp/power and sets STOP (workers finish no new jobs) at the first warning.
# Usage: SRC=b bash stage2/launchers/abl_launch.sh   (SRC=b lidar, a released; default b first)
cd "$(dirname "$0")/../.."; LOG=${ABL_LOG:-/tmp/abl_logs}; mkdir -p $LOG
B=$(cd ../datasets/scand_stars_aligned && pwd); SRC=${SRC:-b}; STAGGER=${STAGGER:-120}
STOP=$LOG/STOP; rm -f $STOP; export B LOG STOP SRC
job() {  # framework seed tag gpu extra...
  fw=$1; seed=$2; tag=$3; gpu=$4; shift 4
  if [ $SRC = a ]; then export S2_STORE=$B/v1_stage2/stage2_v1.npz S2_OUT=$B/v1_stage2/stage2a; else export S2_STORE=$B/v1_stage2b/stage2_v1.npz S2_OUT=$B/v1_stage2b/stage2b; fi
  if [ $fw = stars ]; then source ~/venvs/scand-hst/bin/activate; python stage2/stars_run.py --seed $seed --gpu $gpu --tag $tag "$@" > $LOG/${tag}_s$seed.log 2>&1
  else source stage2/env.sh; CUDA_VISIBLE_DEVICES=$gpu python ours/train_encoder.py --seed $seed --tag $tag "$@" > $LOG/${tag}_s$seed.log 2>&1; fi
}
worker() {  # gpu, then job lines on stdin ("fw seed tag extra...")
  gpu=$1; while read -r fw seed tag rest; do
    [ -e $STOP ] && { echo "STOP set, skipping $tag" >> $LOG/workers.log; continue; }
    echo "$(date +%T) gpu$gpu start $tag" >> $LOG/workers.log; job $fw $seed $tag $gpu $rest
    echo "$(date +%T) gpu$gpu done $tag rc=$?" >> $LOG/workers.log
  done
}
watchdog() {
  while true; do
    nvidia-smi -L | grep -c '^GPU' | grep -q '^4$' || { echo "$(date +%T) GPU LOST" >> $LOG/watch.log; touch $STOP; }
    nvidia-smi --query-gpu=index,temperature.gpu,power.draw --format=csv,noheader >> $LOG/watch.log
    nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | awk '$1>82{f=1} END{exit !f}' && { echo "$(date +%T) HOT" >> $LOG/watch.log; touch $STOP; }
    dmesg 2>/dev/null | tail -n 50 | grep -qi 'Xid' && { echo "$(date +%T) Xid" >> $LOG/watch.log; touch $STOP; }
    sleep 30
  done
}
R=release; [ $SRC = b ] && R=lidar
jobs_for() { fw=$1; echo "$fw 1 ${fw}_${R}_m"; echo "$fw 2 ${fw}_${R}_m"; echo "$fw 0 ${fw}_${R}_m_L16 --latent 16"; echo "$fw 0 ${fw}_${R}_m_L64 --latent 64"; echo "$fw 0 ${fw}_${R}_m_nokl --beta-max 0"
  [ $fw = stars ] && echo "stars 0 stars_${R}_m_nodiff --no-diff" || echo "hybrid 0 hybrid_${R}_m_noctx --no-robot-ctx"; }
export -f job worker; export R
watchdog & WD=$!
# queues: even-indexed jobs to the first GPU of a framework, odd to the second
jobs_for stars  | awk 'NR%2==1' > $LOG/q0; jobs_for stars  | awk 'NR%2==0' > $LOG/q1
jobs_for hybrid | awk 'NR%2==1' > $LOG/q2; jobs_for hybrid | awk 'NR%2==0' > $LOG/q3
PIDS=()
for g in 0 1 2 3; do bash -c "worker $g" < $LOG/q$g & PIDS+=($!); sleep $STAGGER; done
wait "${PIDS[@]}"; kill $WD
