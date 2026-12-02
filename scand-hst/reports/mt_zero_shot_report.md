# Multi-Transmotion zero-shot trajectory prediction on SCAND (Task 1)

Status: trajectory-only, frozen weights. No fine-tuning, no pose tokens, no HST comparison, no classifier (all deferred, see the end).

## 1. Checkpoints (verified by loading)
Source: `release_v1.zip` from github.com/vita-epfl/multi-transmotion (release `ckpt`), extracted to `scand-hst/models/mt_ckpt/release/checkpoints/`; repo clone in `scand-hst/third_party/multi-transmotion/` (GPL-3.0).

| checkpoint | epoch | params | dim / local / social layers | strict load |
|---|---|---|---|---|
| `final_pre_train_ckpt.pth.tar` (general pretrained, 7 datasets, 81 tokens) | 59 | 5.72 M | 128 / 6 / 4 | 0 missing, 0 unexpected |
| `FT_NBA_ckpt.pth.tar` (NBA fine-tuned, trajectory token only) | 23 | 5.72 M | 128 / 6 / 4 | 0 missing, 0 unexpected |

Both: 10 observed + 20 predicted frames at 5 fps (2 s + 4 s), 20 linear heads, no probabilities. Loaded with `weights_only=True`. Loader: `src/scand_hst/mt/load_model.py`.

Facts that affect use:
- Predictions come out in the frame centred on the target's last observed position; add that position back for metric coordinates (the official eval never does this).
- The full model ignores its `masks` tensor. Missing boxes/pose are NaN -> 0 inputs (pretraining zeroed boxes with p=0.3, pose by token dropping). Our adapter feeds zeros for all non-trajectory tokens.
- The official ADE is `min_k mean_t err` and the official FDE is `min_k err_T` taken independently (two different hypotheses can be chosen). Both are oracle metrics that use the ground truth.
- The 20 heads are very diverse: on noiseless straight walks the spread at 4 s is 2.5-4.3 m (std across heads), so the mean of heads is a poor single prediction.

## 2. Data compatibility
- **SNS is not usable for this test.** SNS provides robot odometry (60 scenes, 38-1321 rows) and images; STARS/SNS person positions exist only as 20-row windows (~5 s at ~3.8 Hz, robot frame), too short and wrong rate for 2 s + 4 s at 5 fps. No metric per-person tracks exist beyond those windows.
- **SCAND LiDAR Kalman tracks are the source** (`v1_unified/rec*/lidar_kf_states.parquet`, odom frame, metres, ~10 Hz). Only `observed` rows count; 47% of rows are Kalman-coasted and are excluded.
- Inventory (`reports/mt_inventory.md`, `v1_mt/inventory.json`): 398,557 tracks, 157,279 `confirmed_final`; observed segments split at gaps > 0.4 s. 18,845 tracks give at least one 2+4 s window.
- Windows (`v1_mt/windows.npz`, `window_config.json`): 171,754 windows, 109 recordings, 18,845 tracks, stride 1 s, linear interpolation only inside observed segments (gaps <= 0.4 s), speed cap 3.5 m/s (353 dropped), up to 5 neighbours (observation frames only, nearest first). Split by recording before windowing: train 129,609 / dev 25,643 / test 16,502 windows. 78 recordings reuse `v1_stage2/episodes.parquet` assignments, 31 use a sha256 bucket (`split_manifest.json`).
- Test set: 16,502 windows, 2,301 tracks, 18 recordings. Windows overlap within a track, so confidence intervals below are recording-level bootstraps.
- The target set is biased towards people who walk steadily for >= 5.8 s while the robot sees them. Test future path length at 4 s, quantiles p10/25/50/75/90 (m): 1.54 / 3.57 / 4.92 / 5.57 / 5.96; net displacement 0.83 / 3.41 / 4.84 / 5.53 / 5.90.

## 3. Results (test recordings; 16,502 windows; frozen; hardware RTX PRO 6000 Blackwell, torch 2.14.1)

Errors in metres. "Oracle" = hypothesis chosen using the ground truth (not deployable). Hypothesis count is 20 for all MT rows.

| predictor | ADE | FDE | err@1 s | err@2 s | err@3 s | err@4 s |
|---|---|---|---|---|---|---|
| **Constant velocity** (last 0.8 s) | 0.522 [0.457, 0.597] | 1.063 | 0.220 | 0.480 | 0.760 | 1.063 |
| Zero velocity | 2.249 | 4.235 | 1.092 | 2.155 | 3.201 | 4.235 |
| MT pretrained, oracle minADE20 / minFDE20 (official definition) | 0.507 [0.463, 0.560] | 1.137 | n/a | n/a | n/a | n/a |
| MT pretrained, oracle best-ADE hypothesis per window | 0.507 | 1.263 | 0.198 | 0.419 | 0.704 | 1.263 |
| MT pretrained, mean of 20 hypotheses (single prediction) | 1.570 | 3.872 | 0.373 | 1.231 | 2.456 | 3.872 |
| MT pretrained, median of 20 hypotheses | 1.494 | 3.715 | 0.353 | 1.167 | 2.333 | 3.715 |
| MT pretrained, head 0 | 2.611 | 5.788 | 0.649 | 2.286 | 4.161 | 5.788 |
| MT NBA fine-tuned, oracle minADE20 / minFDE20 | 0.506 [0.463, 0.556] | 1.117 | | | | |
| MT NBA fine-tuned, mean of 20 | 1.549 | 3.793 | 0.378 | 1.226 | 2.422 | 3.793 |

- Oracle best-of-20 beats constant velocity on 45.8% of test windows and is roughly equal on average ADE; at 4 s the oracle trails CV (FDE 1.26 vs 1.06 m). Any deployable single prediction from the heads (mean, median, head 0) is 3-5 times worse than constant velocity, because the model gives no ranking or probability to choose a hypothesis.
- Neighbours help the oracle slightly (minADE 0.59 m with none, 0.46 m with five), while CV does not improve (0.49 -> 0.55 m). Target-only vs with-neighbour results differ little, so the social transformer is not the main factor.
- Latency per window (batched): 2.76 ms pretrained (81-token model), 0.09 ms trajectory-only model.
- Same numbers on all splits are in `v1_mt/summary.json`; dev/train show the same picture (zero-shot, no training involved).

## 4. Checks run before trusting the numbers
- Strict state-dict load; dims and layer counts match the config stored in the checkpoint.
- Unit tests (`tests/test_mt_windows.py`, 5 pass): windows lie inside continuous observed segments with no interpolation across gaps or extrapolation; neighbours carry observation frames only; model input is unchanged when the future is altered; centering round-trips to odom coordinates; constant-velocity baseline is exact on a straight track; splits are disjoint by recording.
- Input scale: scaling coordinates by 0.5 or 2 makes the oracle error worse, so metres is the right unit.
- Synthetic noiseless straight walks: oracle minADE 0.38-0.88 m for 0.4-2.4 m/s (0 m for standing). A perfect straight walker is not matched closely by any of the 20 heads, which is a property of the heads, not of our data.
- In-domain check: `FT_NBA` on the raw NBA test array (converted feet -> metres; target = random player, all other agents as context, 3,000 samples, repo rescale factor) gives oracle minADE20 0.675 m / minFDE20 0.925 m, against constant velocity 3.21 / 6.98 m. This shows our input construction and centering work where the model was trained. I did not reproduce a published number: the exact sampling of targets differs from the official pipeline and I did not look up the paper's value.
- Overlays: `reports/mt_examples_pretrain.png`, `reports/mt_examples_ft_nba.png` (straight, turn, stop, near-neighbour; low- and high-error windows; metre axes; robot odom path). The categories are geometric labels of the tracked window, not behaviour labels. Test-set counts: straight 11,210; turn 278; stop 86; near 6,740.

## 5. Diagnosis
- Does frozen pretraining beat constant velocity? Not as a deployable single predictor. Only the oracle best-of-20 matches CV on average ADE (0.51 vs 0.52 m) and is better at 1-3 s, worse at 4 s.
- Why: hypotheses fan out over about +-4 m at 4 s, which suits basketball/JTA-style motion; for pedestrians moving 1.2 m/s this is too diverse and not ranked. The NBA fine-tuned checkpoint behaves the same, so this is not specific to the general checkpoint.
- Ruled out by checks above: wrong units, coordinate round-trip, padding (no padded persons are fed), leakage of the future, strict-load problems.
- Not ruled out: LiDAR track noise and fragmentation (ground truth is Kalman-filtered VoxelNeXt detections, not verified positions); effect of zero-valued box/pose tokens (an official but out-of-distribution path); domain gap of a robot-mounted viewpoint.
- Poor best-single forecasting does not show that the features are useless for classification; it only shows the heads are not a usable forecaster here.

## 6. Recommendation
1. Do not use "predict trajectory with these heads, then classify" as it stands: no ranking, mean of heads is 3x worse than constant velocity.
2. A latent-space probe is still worth a cheap trial, because it uses features, not the heads: take `out_primary` (target features after the social transformer, 128-D per frame) from the frozen model on observation frames only, pool, and train a linear probe on our recording-grouped splits, compared with the HST/STARS probe. This is Task 2 and I have not started it.
3. Optional before that: a trajectory fine-tune on the train recordings (frozen vs fine-tuned reported separately), and the pose-token experiment on identical windows. Both need a decision from you.
4. Our STARS/SNS classification windows are ~5 s at ~3.8 Hz, so a classifier on those windows cannot use the full 2 s + 4 s protocol directly; the probe needs a separate decision on observation length and resampling (e.g. 10 frames at 5 fps from the same 20-row windows).

## 7. Reproduce
```
source ~/venvs/scand-hst/bin/activate; cd scand-hst; export PYTHONPATH=src
python -m scand_hst.mt.inventory
python -m scand_hst.mt.build_windows
CUDA_VISIBLE_DEVICES=0 python -m scand_hst.mt.eval_frozen --model pretrain     # then --model ft_nba
python -m scand_hst.mt.summarize
python -m scand_hst.mt.plot_examples --model pretrain
python -m pytest -q tests/test_mt_windows.py
```
Outputs: `datasets/scand_stars_aligned/v1_mt/` (windows, split manifest, per-window metrics, test predictions, summary). Logs: `scand-hst/logs/mt_eval_*.log`. Checkpoint provenance: release_v1.zip (279,871,865 bytes) from the URL in section 1; release_v1.zip sha256 starts `fde1d81fbc05851c`; repo commit `83fe814f87762b0cd2ba7c028a8f5c7196f88ae9`.
