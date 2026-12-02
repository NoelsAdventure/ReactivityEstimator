#!/bin/bash
# Embed the all-399 survey windows with the finished 2A seed-0 encoders (light jobs, one at a time), then score.
cd /home/nail/Noel/social-nav/scand-hst; export PYTHONPATH=src
source stage2/env.sh
CUDA_VISIBLE_DEVICES=0 SNS_DIR=sns_native_all python stage2/abl_embed.py hybrid hybrid_release_m_s0
CUDA_VISIBLE_DEVICES=0 SNS_DIR=sns_native_all_filled python stage2/abl_embed.py hybrid hybrid_release_m_s0
deactivate 2>/dev/null; source ~/venvs/scand-hst/bin/activate; export PYTHONPATH=src
CUDA_VISIBLE_DEVICES=2 SNS_DIR=sns_native_all_filled python stage2/abl_embed.py stars stars_release_m_s0
echo EMBED_DONE
