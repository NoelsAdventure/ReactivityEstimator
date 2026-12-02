#!/bin/bash
# from-scratch (random init) runs, sequential, GPU 1: 30 epochs, lr 3e-4 (lr x0.1 from epoch 24)
source ~/venvs/scand-hst/bin/activate; cd /home/nail/Noel/social-nav/scand-hst; export PYTHONPATH=src CUDA_VISIBLE_DEVICES=1
for m in traj_only pose_local; do
  python -W ignore -m scand_hst.mt.finetune --mode $m --seed 0 --scratch --epochs 30 --lr 3e-4 > logs/mt_scratch_${m}_s0.log 2>&1
done
