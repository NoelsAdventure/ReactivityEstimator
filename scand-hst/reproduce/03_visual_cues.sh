#!/bin/bash
# Step 3: the VISUAL CUES (body / head orientation) for both evaluation sets.
#  a) camera people of the 3,672 heuristic people: ViTDet-H boxes + HMR 2.0 body/head yaw on every SCAND bag (~4 h GPU), re-tracked per person
#     -> v2_best/rec<N>/camera_people_best.parquet, v1_mt_vit/rec<N>/tracks.parquet (body_yaw, head_yaw used by ours/cues.py)
#  b) SocialNav-SUB survey people (399): survey windows + BlazePose body/head yaw from the released frames
#     -> v1_stage2/stage2a/sns_native_all_filled/{sns_test_v1.npz, people.csv, cues.npz}
# Needs the SMPL model (download_weights.sh) for HMR 2.0.
source "$(dirname "$0")/_common.sh"
step best_bags      phalp python -m scand_hst.best_bags --gpu 0 --recordings $(recs)
step retrack_vitdet s1 python -m scand_hst.mt.retrack_vitdet --recs $(recs)
step survey_windows s1 python stage2/sns_native_all.py
step survey_cues    s1 python stage2/survey/native_all_cues.py
fill() {  # the survey set used everywhere = gap-filled windows (byte-identical copy/rename of the builder's outputs)
  mkdir -p "$S2A/sns_native_all_filled"
  cp "$S2A/sns_native_all/sns_test_filled.npz" "$S2A/sns_native_all_filled/sns_test_v1.npz"
  cp "$S2A/sns_native_all/people.csv" "$S2A/sns_native_all/cues.npz" "$S2A/sns_native_all_filled/"
}
step survey_filled fill
echo "Visual cues done. Next: bash scand-hst/reproduce/04_stores.sh"
