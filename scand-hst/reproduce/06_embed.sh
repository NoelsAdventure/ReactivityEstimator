#!/bin/bash
# Step 6: embed the evaluation people with every frozen encoder.
#   survey people (399)          abl_embed.py on sns_native_all_filled            -> <run>/human_latents_sns_native_all_filled.npy
#   forecast runs                timeline_fc_build.py extends the survey windows with the HST forecast, then abl_embed on the forecast store
#   timeline windows             abl_embed on timeline_filled / timeline_extra (Ours, 3 seeds)
#   3,672 heuristic people (MT)  scand_hst.mt.latent_behaviour                      -> v1_mt_vit/ft_eval/behaviour_latents.npz (lat0 traj, lat1 pose, near-pass label yp)
source "$(dirname "$0")/_common.sh"
SEEDS=${SEEDS:-0 1 2}
for s in $SEEDS; do
  step "embed_ours_s$s"  tfenv env SNS_DIR=sns_native_all_filled python stage2/abl_embed.py hybrid "hybrid_release_m_s$s"
  step "embed_stars_s$s" s1    env SNS_DIR=sns_native_all_filled python stage2/abl_embed.py stars "stars_release_m_s$s"
  for tl in timeline_filled timeline_extra; do step "embed_ours_${tl}_s$s" tfenv env SNS_DIR=$tl python stage2/abl_embed.py hybrid "hybrid_release_m_s$s"; done
done
step fc_survey_windows tfenv env FC_DIR=sns_native_all_filled python stage2/timeline_fc_build.py
FCENV=(env S2_STORE="$FC/stage2_v1.npz" S2_OUT="$FC/stage2a" S2_T=32 SNS_DIR=sns_native_all_filled)
step embed_stars_fc_s0  s1    "${FCENV[@]}" python stage2/abl_embed.py stars stars_fc_s0
step embed_hybrid_fc_s0 tfenv "${FCENV[@]}" python stage2/abl_embed.py hybrid hybrid_fc_s0
step mt_behaviour_latents s1 python -m scand_hst.mt.latent_behaviour
echo "Embeddings done. Next: bash scand-hst/reproduce/07_results.sh"
