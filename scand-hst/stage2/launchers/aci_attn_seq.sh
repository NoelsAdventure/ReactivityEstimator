#!/bin/bash
# ACI-attention STARS sweep, one job at a time on one GPU. Usage: GPU=0 bash stage2/launchers/aci_attn_seq.sh "none:0 dist:1:0 ..."   (kind:seed or kind:factor:seed)
# OBS_ONLY=1 adds --obs-only (tag suffix _obs). Never GPU3. Store = v1_stage2_fc (T=32). Logs: /tmp/abl_logs/aci_<tag>_s<seed>.log, queue log /tmp/abl_logs/aci_seq_gpu$GPU.log
cd "$(dirname "$0")/../.."; GPU=${GPU:-0}; [ "$GPU" = "3" ] && { echo "GPU3 is not allowed"; exit 1; }
LOG=/tmp/abl_logs; mkdir -p $LOG; B=$(cd ../datasets/scand_stars_aligned && pwd)
export S2_STORE=$B/v1_stage2_fc/stage2_v1.npz S2_OUT=$B/v1_stage2_fc/stage2a S2_T=32; source ~/venvs/scand-hst/bin/activate
for job in $1; do
  IFS=: read -r kind a b <<< "$job"
  if [ "$kind" = "none" ]; then seed=$a; tag=aci_none; args=""; else f=$a; seed=$b; tag=aci_${kind}_f${f}; args="--aci $kind --q0-factor $f"; fi
  [ -n "$OBS_ONLY" ] && { tag=${tag}_obs; args="$args --obs-only"; }   # OBS_ONLY=1: node features + edge pooling from observed rows only
  [ -f $S2_OUT/${tag}_s${seed}/latents.npz ] && { echo "$(date +%T) skip $tag s$seed (done)" >> $LOG/aci_seq_gpu$GPU.log; continue; }
  echo "$(date +%T) start $tag s$seed" >> $LOG/aci_seq_gpu$GPU.log
  python stage2/stars_run.py --seed $seed --gpu $GPU --tag $tag $args > $LOG/${tag}_s${seed}.log 2>&1 || echo "$(date +%T) FAILED $tag s$seed" >> $LOG/aci_seq_gpu$GPU.log
  echo "$(date +%T) done $tag s$seed" >> $LOG/aci_seq_gpu$GPU.log
done
