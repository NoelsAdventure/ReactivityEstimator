#!/bin/bash
# Waits for the 2A cue encoders (mshc, mshd, mshcd; 3 seeds), embeds them with real / masked / shuffled cues and runs the cue test (seeds 0-2); then waits for the architecture ablations and scores them on all 399 people.
cd /home/nail/Noel/social-nav/scand-hst; LOG=/tmp/abl_logs/post_train_eval.log; B=$(cd ../datasets/scand_stars_aligned && pwd); O=$B/v1_stage2/stage2a; A2=$B/v1_stage2/stage2_v1.npz
emb_h() { ( export PYTHONPATH=src; source stage2/env.sh; CUDA_VISIBLE_DEVICES=${GPUE:-1} S2_STORE=$A2 S2_OUT=$O CUE_MODE=${3:-none} SNS_DIR=${4:-sns_native_all} python stage2/abl_embed.py hybrid $1 2>&1 | grep -v -i "warn\|^20\|^I0\|^W0" | tail -1 ) >> $LOG 2>&1; }
emb_s() { ( source ~/venvs/scand-hst/bin/activate; export PYTHONPATH=src; CUDA_VISIBLE_DEVICES=${GPUE:-1} S2_STORE=$A2 S2_OUT=$O SNS_DIR=sns_native_all_filled python stage2/abl_embed.py stars $1 2>&1 | grep -v -i warn | tail -1 ) >> $LOG 2>&1; }
ready() { for r in "$@"; do [ -f $O/$r/run.json ] || return 1; done; return 0; }
CUES=(); for t in mshc mshd mshcd; do for s in 0 1 2; do CUES+=(hybrid_release_${t}_s$s); done; done
until ready "${CUES[@]}"; do sleep 120; done
echo "$(date +%T) cue encoders done, embedding" >> $LOG
for r in "${CUES[@]}"; do for m in none mask shuffle; do emb_h $r $m sns_native_all; done; done
source ~/venvs/scand-hst/bin/activate; export PYTHONPATH=src
for s in 0 1 2; do CUDA_VISIBLE_DEVICES=1 python stage2/cue_arch_all399.py $s >> $LOG 2>&1; done
echo "$(date +%T) CUE_TEST_DONE" >> $LOG
HY=(); ST=(); for v in L16 L64 nokl noctx; do for s in 0 1 2; do HY+=(hybrid_release_m_${v}_s$s); done; done; for v in L16 L64 nokl nodiff; do for s in 0 1 2; do ST+=(stars_release_m_${v}_s$s); done; done
until ready "${HY[@]}" "${ST[@]}"; do sleep 120; done
echo "$(date +%T) ablations done, embedding" >> $LOG
for r in "${HY[@]}"; do emb_h $r none sns_native_all_filled; done; for r in "${ST[@]}"; do emb_s $r; done
source ~/venvs/scand-hst/bin/activate; export PYTHONPATH=src
fam='{"hybrid baseline":["hybrid_release_m","sns_native_all_filled",[0,1,2]],"hybrid latent 16":["hybrid_release_m_L16","sns_native_all_filled",[0,1,2]],"hybrid latent 64":["hybrid_release_m_L64","sns_native_all_filled",[0,1,2]],"hybrid no KL":["hybrid_release_m_nokl","sns_native_all_filled",[0,1,2]],"hybrid no robot context":["hybrid_release_m_noctx","sns_native_all_filled",[0,1,2]],"STARS baseline":["stars_release_m","sns_native_all_filled",[0,1,2]],"STARS latent 16":["stars_release_m_L16","sns_native_all_filled",[0,1,2]],"STARS latent 64":["stars_release_m_L64","sns_native_all_filled",[0,1,2]],"STARS no KL":["stars_release_m_nokl","sns_native_all_filled",[0,1,2]],"STARS no step-difference input":["stars_release_m_nodiff","sns_native_all_filled",[0,1,2]]}'
ALL399_OUT=arch_ablation.json CUDA_VISIBLE_DEVICES=1 python stage2/all399_eval.py "$fam" >> $LOG 2>&1
echo "$(date +%T) POST_TRAIN_EVAL_DONE" >> $LOG
