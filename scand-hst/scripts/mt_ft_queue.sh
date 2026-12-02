#!/bin/bash
# sequential fine-tuning queue (one job at a time, GPU 1)
source ~/venvs/scand-hst/bin/activate; cd /home/nail/Noel/social-nav/scand-hst; export PYTHONPATH=src CUDA_VISIBLE_DEVICES=1
for job in "traj_only 0" "pose_local 0" "pose_global 0" "traj_only 1" "traj_only 2"; do
  set -- $job
  python -W ignore -m scand_hst.mt.finetune --mode $1 --seed $2 > logs/mt_ft_$1_s$2.log 2>&1
done
