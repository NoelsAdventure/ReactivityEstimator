#!/bin/bash
# Step 7: every result of the main comparison (figures in reports/, numbers in reports/*.json), then compare the numbers with the committed ones.
#   heuristic test (rule-v3 + veto labels, 3,672 people, 5-fold CV)   compare_encoders_heuristic.py, p2r/f1_distance_ours.py, latent/latent_p2r_v3_3x1.py
#   survey test (399 people): trained on Ours labels -> survey         f1_distance_v3train_survey.py, v3veto_transfer_survey.py, p2r/f1_by_observed_steps.py, p2r/scenario_f1_survey3.py
#   survey cross-validation                                           f1_distance_survey_cv4.py
#   timeline score (rule-v3 label + estimator over time) and video    timeline_v3_score.py, timeline/timeline_video_v3.py
# CPU only; about 1 h (mostly loading the 3,672 people). The timeline video reads camera frames from the SCAND bags.
source "$(dirname "$0")/_common.sh"
export SNS_DIR=sns_native_all_filled FORCE=1
M4="STARS,Hybrid,Hybrid + visual cues,Hybrid + HST forecast"
step res_heuristic      s1 env LABEL=v3veto python stage2/compare_encoders_heuristic.py
step res_heuristic_mt   s1 env LABEL=v3veto ONLY="MT,MT (pose)" SUFO=_mt python stage2/compare_encoders_heuristic.py
step res_heuristic_4    s1 env LABEL=v3veto ONLY="$M4" SUFO=_4 python stage2/compare_encoders_heuristic.py
step res_f1_ours        s1 python stage2/p2r/f1_distance_ours.py
step res_latent_pca     s1 python stage2/latent/latent_p2r_v3_3x1.py
step res_survey_6       s1 python stage2/f1_distance_v3train_survey.py
step res_survey_4       s1 env ONLY="$M4" SUFO=_4 python stage2/f1_distance_v3train_survey.py
step res_survey_agree50 s1 env AGREE_GT=0.5 python stage2/f1_distance_v3train_survey.py
step res_survey_cv      s1 python stage2/f1_distance_survey_cv4.py
step res_transfer       s1 python stage2/v3veto_transfer_survey.py
step res_observed_steps s1 python stage2/p2r/f1_by_observed_steps.py
step res_scenarios      s1 python stage2/p2r/scenario_f1_survey3.py
step res_timeline       s1 python stage2/timeline_v3_score.py
step res_timeline_video s1 python stage2/timeline/timeline_video_v3.py all
s1 python reproduce/check_results.py "${CHECK_TOL:-auto}"
