# stage2

Stage 2+ code around our method: baselines, data stores, survey evaluation and the person→robot analyses. **Our method itself is in [`../ours/`](../ours/README.md).**

**Top level = shared modules and the main pipeline.** Every file here is imported, `exec`-reused (several analyses `exec` the head of `p2r_improve.py`, `scenario_heuristic.py`, `v3veto_transfer_survey.py`) or launched by another file, so do not move or rename them without updating the callers. **Subfolders = stand-alone analyses** that nothing else depends on; each starts with a one-line header that puts `stage2/` on the import path, so run them from `scand-hst/` exactly as their docstring says.

| Folder | Content |
|---|---|
| (top level) | shared code and pipeline: `common.py` (store, splits, probes, metrics), `env.sh` (TF env), STARS training (`stars_run.py`; our Hybrid encoder is in `../ours/`), embedding and probes (`abl_embed.py`, `abl_probe.py`, `probe_run.py`), survey windows (`sns_native_all.py`, `native_all_*.py`), person→robot data and labels (`p2r_data.py`, `p2r_improve.py`, `scenario_heuristic.py`), HST forecast stores (`hst_forecast_*.py`), ACI attention (`aci_attn*.py`, `traj_aci*.py`, `camhmr_*.py`), timeline windows/scoring/video (`timeline_*.py`), the main comparisons (`compare_encoders_*.py`, `f1_distance_*.py`, `v3veto_transfer_survey.py`, `classifier_compare_survey.py`, `classifier_compare_mt.py`), artifact/guide builders (`stage2_guide.py`, `*_section.py`, `*_artifact.py`) |
| `p2r/` | person→robot analyses and figures: rule tuning (`tune_rule_v3.py`, `veto_heuristic_eval.py`), error strata and scenarios, F1 by distance / observed steps, full-track features, galleries |
| `survey/` | human-survey studies: visual cues, agreement, classifier variants, SNS test builds, parity checks |
| `latent/` | latent-space figures (PCA / t-SNE), e.g. `latent_p2r_v3_3x1.py` |
| `aci/` | ACI forecast-uncertainty checks and plots |
| `timeline/` | extra timeline scoring and videos (`timeline_video_v3.py` = rule-v3 label video) |
| `training/` | `abl_finetune_stars.py` |
| `launchers/` | sequential GPU queues (`abl_*_seq.sh`, `*_eval.sh`); run from `scand-hst/` (most `cd` there themselves) |

`MOVES.json` maps each moved file's old `stage2/<name>` path to its folder (tidy of 2026-12-02), for old notes and reports that still cite the flat path.

Env: analyses use `~/venvs/scand-hst` (`requirements.txt` one level up); TensorFlow training/embedding uses `~/venvs/stage2` (`requirements-stage2.txt`, then `source stage2/env.sh`).
