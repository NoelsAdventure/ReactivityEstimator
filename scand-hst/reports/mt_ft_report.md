# Multi-Transmotion fine-tuned on SCAND (ViTDet-H + HMR2 camera tracks): trajectory prediction

Protocol: recording-level split (train / validation=dev / test), ft_NBA recipe (Adam 1e-4, 25 epochs, lr x0.1 from epoch 20, clip 1.0, min-ADE20 loss, init = `final_pre_train_ckpt`), best checkpoint chosen on validation minADE20, evaluated on the SAME 3,322 test windows (681 tracks, 15 recordings). Train windows: 93,201 (stride 0.2 s, train recordings only); validation/test stride 1 s. 10 obs + 20 pred frames at 5 fps, 20 hypotheses. Metric: official minADE20 = min_k mean_t err, minFDE20 = min_k err_T (independent mins; ORACLE, uses ground truth). GT = camera-estimated positions (HMR2 foot/depth). CIs: recording bootstrap (2000).

## Results (test, metres)
| model | minADE20 [95% CI] | minFDE20 | mean-of-20 ADE | best-hyp err @1/2/3/4 s |
|---|---|---|---|---|
| constant velocity (last 0.8 s) | 1.098 [0.84, 1.34] | 2.047 | - | 0.57 / 1.03 / 1.52 / 2.05 (CV error) |
| zero-shot trajectory only | 0.840 [0.75, 0.95] | 1.288 | 2.369 | 0.66 / 0.77 / 0.96 / 1.57 |
| zero-shot + pose local | 0.656 [0.60, 0.72] | 0.930 | 1.797 | 0.55 / 0.62 / 0.73 / 1.14 |
| zero-shot + pose global | 0.610 [0.54, 0.68] | 0.815 | 1.541 | 0.53 / 0.56 / 0.66 / 1.03 |
| **FT trajectory only** (seeds 0/1/2) | 0.354 / 0.356 / 0.355 | 0.473 / 0.477 / 0.469 | 0.788 / 0.783 / 0.773 | seed 0: 0.29 / 0.33 / 0.38 / 0.60 |
| **FT traj + pose local** (seed 0) | **0.344** [0.26, 0.43] | 0.446 | 0.747 | 0.28 / 0.33 / 0.38 / 0.58 |
| FT traj + pose global (seed 0) | 0.353 [0.27, 0.43] | 0.461 | 0.766 | 0.29 / 0.33 / 0.39 / 0.60 |

(CIs on a single model span recording-to-recording variability and are wide; the paired differences below are on identical windows.)
Validation minADE20 (best epoch): traj-only 0.273/0.273/0.272, pose local 0.264 (ep 10), pose global 0.273 (ep 11); init values 0.69 / 0.74 / 0.65.
Single-prediction proxy (mean of the 20 heads) is now better than constant velocity: 0.75-0.79 m vs 1.10 m (frozen: 1.5-2.4 m). Heads still have no probabilities: best-of-20 is an oracle, not a deployable forecast.
Latency 0.05 ms/window (traj-only) and 0.6 ms/window (pose), batched on one GPU. GT displacement over 4 s: path median 5.0 m, net median 4.0 m (p10-p90 net 0.6-5.5 m).

## Paired differences in minADE20 (identical test windows, recording bootstrap)
- FT traj-only - frozen traj-only: -0.486 [-0.672, -0.345]
- FT pose local - frozen pose local: -0.311 [-0.436, -0.224]; FT pose global - frozen pose global: -0.257 [-0.346, -0.201]
- **pose local - traj-only (seed 0): -0.0096 [-0.0129, -0.0050]** (better on 53% of windows); traj-only seed range 0.0015
- pose local - pose local shuffled (pose of another window): -0.019 [-0.028, -0.014]; - zeroed pose: -0.024 [-0.033, -0.014]
- pose global - traj-only: -0.0012 [-0.0058, +0.0036]; - shuffled -0.0022 [-0.0037, -0.0013]; - rigid body -0.0012 [-0.0030, +0.0003]; - zeroed -0.027 [-0.039, -0.020]
- pose local - pose global: -0.0085 [-0.0126, -0.0052]

## Reading
1. Fine-tuning is the large effect: 0.84 -> 0.35 m minADE20 (frozen oracle was ~ constant velocity; now 3x better than CV at 4 s on the oracle metric, and the mean-of-20 beats CV).
2. Visual cues: a small but statistically supported gain only for the root-relative pose model (-0.010 m, ~3%; CI excludes 0, larger than the 0.0015 m trajectory-only seed range), and it is content-dependent (shuffled / zeroed pose are worse by 0.02 m). Pose with translation (global) gives no gain over trajectory-only, consistent with the translation already being in the trajectory token.
3. Caveats: pose runs have ONE seed; shuffled pose is also out-of-distribution, so "worse with shuffled pose" shows the model uses pose, not which part of it (articulation vs body orientation/heading proxy); the gain is ~1 cm-scale compared with the camera-position noise (~0.15-0.6 m) of the GT; 14 of 39 joints, trajectory-only loss; unified joint-id assignment and pose frame not verifiable (see zero-shot report). Do not read this as a large visual-cue effect.

## Gate for the latent figure (fixed before the results)
(1) FT beats zero-shot with paired CI excluding 0: yes. (2) pose beats traj-only FT, CI excludes 0 and gap > traj-only seed spread: yes for pose local, NO for pose global. (3) real pose beats shuffled and zeroed (and rigid for global): yes for local; global fails vs rigid. Latent figure built for pose local only.

## Latent (`reports/mt_ft_latent_2x2_classes.png`, `mt_ft_latent_2x2_net4s.png`)
Rows PCA / t-SNE; columns FT trajectory-only vs FT trajectory+pose local; target-person token after the social transformer at the last observed frame, 128-D, 3,322 test windows, standardised. Colours are track-geometry labels (straight/slow/stop/turn), not behaviour labels, and they use the future. Trajectory-only latent from a hook on `global_former` of the ft_NBA class (that model has trajectory tokens only). Pose latent shows a clearer separation of stops (t-SNE); recording-grouped 5-fold logistic probe balanced accuracy 0.459 (traj-only) vs 0.473 (pose), chance 0.20, a small difference not tested for significance. Behaviour labels (STARS/SNS) are not attached.

## Files / reproduce
`models/mt_ft/*/{best.pt,history.json,config.json}`; `reports/mt_ft_horizon.png`, `mt_ft_examples_{a,b}.png` (median and 95th-percentile error windows per straight/turn/stop/near-neighbour category, 3 models side by side, with 20 hypotheses, best hypothesis, mean-of-20, CV, observed, GT, robot odom); `datasets/scand_stars_aligned/v1_mt_vit/ft_eval/` (per-window errors, predictions, summary.json, latent_summary.json).
```
source ~/venvs/scand-hst/bin/activate; cd scand-hst; export PYTHONPATH=src CUDA_VISIBLE_DEVICES=1
scripts/mt_ft_queue.sh                               # fine-tunes (sequential)
python -m scand_hst.mt.eval_finetuned; python -m scand_hst.mt.summarize_ft; python -m scand_hst.mt.latent_ft
```
