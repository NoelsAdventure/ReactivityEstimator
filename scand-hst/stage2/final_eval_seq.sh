#!/bin/bash
# After ALL training queues finish: embed and score (1) cue seed 2, (2) own-camera 2C, (3) fused 2F encoders on the survey cohorts, and the same-people comparison. Light jobs, GPU 1, one at a time.
cd /home/nail/Noel/social-nav/scand-hst; LOG=/tmp/abl_logs/final_eval.log; B=$(cd ../datasets/scand_stars_aligned && pwd); export PYTHONPATH=src
while pgrep -f "[c]ue2a_seq|[c]am2c_seq|[f]us2f_seq|[h]ybrid_run.py|[s]tars_run.py" >/dev/null; do sleep 60; done
echo "$(date +%T) training finished, evaluating" >> $LOG
emb_h() { ( source stage2/env.sh; export PYTHONPATH=src; CUDA_VISIBLE_DEVICES=1 S2_STORE=$1 S2_OUT=$2 CUE_MODE=${5:-none} SNS_DIR=$4 python stage2/abl_embed.py hybrid $3 2>&1 | grep -v -i "warn\|^20\|^I0\|^W0" | tail -1 ) >> $LOG 2>&1; }
emb_s() { ( source ~/venvs/scand-hst/bin/activate; export PYTHONPATH=src; CUDA_VISIBLE_DEVICES=1 S2_STORE=$1 S2_OUT=$2 SNS_DIR=sns_native_all_filled python stage2/abl_embed.py stars $3 2>&1 | grep -v -i warn | tail -1 ) >> $LOG 2>&1; }
A2=$B/v1_stage2/stage2_v1.npz; O2=$B/v1_stage2/stage2a
for m in none mask shuffle; do emb_h $A2 $O2 hybrid_release_mh_s2 sns_native_all $m; done
for tag in cam:v1_stage2c fus:v1_stage2f; do k=${tag%%:*}; d=${tag##*:}; S=$B/$d/stage2_v1.npz; SF=$B/${d}_filled/stage2_v1.npz; O=$B/$d/stage2${d: -1}
  for s in 0 1 2; do emb_h $S $O hybrid_${k}_m_s$s sns_native_all; emb_s $SF $O stars_${k}_m_s$s; done; done
source ~/venvs/scand-hst/bin/activate; export PYTHONPATH=src
CUDA_VISIBLE_DEVICES=1 python stage2/cue_arch_all399.py 2 >> $LOG 2>&1
python - <<'PY' >> $LOG 2>&1
import pandas as pd
B="/home/nail/Noel/social-nav/datasets/scand_stars_aligned"; a=pd.read_csv(B+"/v1_stage2c/stage2c/sns_native_all/people.csv"); b=pd.read_csv(B+"/v1_stage2f/stage2f/sns_native_all/people.csv")
c=a.merge(b[["clip","person"]],on=["clip","person"]); c.to_csv("/tmp/common_people.csv",index=False); print("common own-camera and fused survey people:",len(c))
PY
fam() { echo "{\"hybrid $1\":[\"hybrid_$2_m\",\"sns_native_all\",[0,1,2]],\"STARS $1\":[\"stars_$2_m\",\"sns_native_all_filled\",[0,1,2]]}"; }
for k in cam:v1_stage2c fus:v1_stage2f; do t=${k%%:*}; d=${k##*:}; O=$B/$d/stage2${d: -1}; SF=$B/${d}_filled/stage2_v1.npz
  S2_OUT=$O S2_STORE=$SF ALL399_OUT=${t}_full.json CUDA_VISIBLE_DEVICES=1 python stage2/all399_eval.py "$(fam $t $t)" >> $LOG 2>&1
  S2_OUT=$O S2_STORE=$SF SUBSET_FROM=/tmp/common_people.csv ALL399_OUT=${t}_common.json CUDA_VISIBLE_DEVICES=1 python stage2/all399_eval.py "$(fam $t $t)" >> $LOG 2>&1; done
SUBSET_FROM=/tmp/common_people.csv ALL399_OUT=native_common.json CUDA_VISIBLE_DEVICES=1 python stage2/all399_eval.py '{"hybrid native":["hybrid_release_m","sns_native_all",[0,1,2]],"STARS native":["stars_release_m","sns_native_all_filled",[0,1,2]]}' >> $LOG 2>&1
echo "$(date +%T) FINAL_EVAL_DONE" >> $LOG
