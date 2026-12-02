#!/bin/bash
# Hybrid (TF) ACI-attention runs, one at a time on one GPU. Usage: GPU=0 bash stage2/launchers/hybrid_aci_seq.sh "none:0 norm_h:1"  (kind:seed); always --obs-only.
# Tags: hybrid_none_obs_s<seed>, hybrid_norm_h_f1_obs_s<seed>. Never GPU3. Store = v1_stage2_fc (T=32). Logs /tmp/abl_logs/<tag>_s<seed>.log.
cd "$(dirname "$0")/../.."; GPU=${GPU:-0}; [ "$GPU" = "3" ] && { echo "GPU3 is not allowed"; exit 1; }
LOG=/tmp/abl_logs; mkdir -p $LOG; B=$(cd ../datasets/scand_stars_aligned && pwd); EP=${EPOCHS:-300}
export S2_STORE=$B/v1_stage2_fc/stage2_v1.npz S2_OUT=$B/v1_stage2_fc/stage2a S2_T=32; source stage2/env.sh
for job in $1; do
  IFS=: read -r kind seed <<< "$job"
  if [ "$kind" = "none" ]; then tag=hybrid_none_obs; args="--obs-only"; else tag=hybrid_norm_h_f1_obs; args="--aci norm_h --q0-factor 1 --obs-only"; fi
  [ -n "$TAGSUF" ] && tag=${tag}${TAGSUF}
  [ -f $S2_OUT/${tag}_s${seed}/latents.npz ] && { echo "$(date +%T) skip $tag s$seed" >> $LOG/hybrid_aci_gpu$GPU.log; continue; }
  echo "$(date +%T) start $tag s$seed" >> $LOG/hybrid_aci_gpu$GPU.log
  CUDA_VISIBLE_DEVICES=$GPU python ours/train_encoder.py --seed $seed --tag $tag --epochs $EP $args > $LOG/${tag}_s${seed}.log 2>&1 || echo "$(date +%T) FAILED $tag s$seed" >> $LOG/hybrid_aci_gpu$GPU.log
  echo "$(date +%T) done $tag s$seed" >> $LOG/hybrid_aci_gpu$GPU.log
done
