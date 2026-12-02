# Multi-Transmotion, original released weights, zero-shot on JRDB (human-annotated tracks)

No training, no fine-tuning: `final_pre_train_ckpt` (general pretrained) and `FT_NBA_ckpt` (NBA fine-tune) from the vita-epfl release, trajectory-only input (pose/box tokens zero, as in the SCAND Task-1 run), 20 hypotheses.

## Data / protocol
- JRDB 3D pedestrian boxes (human-annotated, 15 Hz, track ids) in the robot frame + robot odometry -> global frame; every 3rd frame -> 5 fps; 10 obs + 20 pred frames (2 s + 4 s); target present in all 30 frames; neighbours (max 5, within 10 m, present in the 10 observed frames, robot not an input); 1 s speed <= 3 m/s; stride 1 s. Code: `src/scand_hst/mt/jrdb_windows.py`, `eval_frozen.py` (same metric code as SCAND), `jrdb_summary.py`.
- "HST-test scenes" = the 9 labelled scenes of HST's JRDB `TEST_SCENES` (the other 9 are `_test` sequences with tracker outputs only, no ground truth, not used): 21,992 windows, 642 tracks, 9 scenes. All 27 labelled sequences: 47,126 windows.
- Not the HST protocol (HST: 3 Hz, 6 obs + 12 pred, 6 modes); numbers are comparable to the SCAND runs, not to HST's.
- Caveat: JRDB data was part of MT's pretraining mix and the pretraining split is not stated, so this is not a clean zero-shot test.

## Results (metres; oracle = best of 20 chosen with the ground truth; 95% CI over scenes)
| subset | model / baseline | minADE20 | minFDE20 | mean-of-20 ADE |
|---|---|---|---|---|
| HST-test scenes (21,992) | MT pretrain | 0.222 [0.13, 0.42] | 0.382 | 0.876 |
| | MT FT_NBA | 0.254 [0.16, 0.45] | 0.464 | 0.931 |
| | constant velocity | 0.385 [0.23, 0.71] (ADE) | 0.763 (FDE) | |
| | zero velocity | 0.538 [0.28, 1.07] (ADE) | 0.965 (FDE) | |
| moving people, 4 s net > 1 m (5,526) | MT pretrain | 0.555 [0.42, 0.65] | 1.035 | 1.635 |
| | MT FT_NBA | 0.570 | 1.059 | 1.634 |
| | constant velocity | 0.865 | 1.766 | |
| | zero velocity | 1.768 | 3.285 | |
| all 27 sequences (47,126) | MT pretrain | 0.292 | 0.557 | 1.073 |
| | constant velocity | 0.418 | 0.844 | |

Oracle error of the pretrain model at 1/2/3/4 s (HST-test scenes): 0.14 / 0.21 / 0.28 / 0.45 m, constant velocity 0.17 / 0.36 / 0.55 / 0.76 m.
Ground truth in the HST-test scenes: 67% of windows have 4 s net displacement < 0.5 m (median path 0.43 m, p90 4.4 m), many people stand.

## Reading
1. Unlike on SCAND (oracle best-of-20 ~ constant velocity), on JRDB the oracle best-of-20 is clearly better than constant velocity (0.22 vs 0.39 overall, 0.56 vs 0.87 on moving people), with the scene-level interval below constant velocity's mean. The pretrain checkpoint is better than FT_NBA.
2. As on SCAND, the mean-of-20 (0.88) is worse than constant velocity (0.39) and even zero velocity (0.54): the heads give a diverse set, not a usable single prediction, and there are no probabilities to pick one.
3. Oracle best-of-20 uses the ground truth, and 20 diverse hypotheses on mostly standing people are an easy target; read it as an upper bound.
Outputs: `datasets/jrdb/mt_zero_shot/{windows.npz,metrics_pretrain.npz,metrics_ft_nba.npz,pred_*_test.npz,jrdb_summary.json,window_config.json}`.
Reproduce: `PYTHONPATH=src python -m scand_hst.mt.jrdb_windows; CUDA_VISIBLE_DEVICES=1 python -m scand_hst.mt.eval_frozen --model pretrain --windows ../datasets/jrdb/mt_zero_shot/windows.npz --out ../datasets/jrdb/mt_zero_shot; python -m scand_hst.mt.jrdb_summary`.
