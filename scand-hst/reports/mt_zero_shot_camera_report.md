# Multi-Transmotion zero-shot, CAMERA-ONLY tracks (addendum to mt_zero_shot_report.md)

Same frozen checkpoints, same protocol (10 obs + 20 pred at 5 fps), same evaluation code; only the trajectory source changes. No LiDAR, no fused tracks, no `person_uid`, no smoothing.

## Source and filters (`src/scand_hst/mt/build_windows_cam.py`)
- YOLO12m + ByteTrack camera people from `v1_bulk/rec*/camera_people.parquet`; positions `ox,oy` = camera ground-plane projection in the odom frame (estimated extrinsics, ~1.6-2.2 m bias vs LiDAR, jittery: median second difference 0.45 m).
- Rows: `position_valid` (not cut off, range < 25 m). Continuous segment: gaps <= 0.4 s. Target: median detection confidence >= 0.5 over the window. Speed check on 1 s displacement <= 3 m/s (a 0.2 s cap would reject noise). Up to 5 neighbours (observation frames only, within 10 m).
- Identity = ByteTrack id; switches are not detected. 9 recordings have no camera detections (118-120, 133-138), so 100 recordings are available (92 yield windows).
- Output `datasets/scand_stars_aligned/v1_mt_cam/`: 8,018 windows, 1,239 tracks, 92 recordings (train 5,911 / dev 988 / test 1,119) against 171,754 windows for LiDAR. The speed check removed 9,576 candidate windows, more than were kept, so the surviving set is biased towards smoother tracks. Same recording-level splits as the LiDAR run.
- Test: 1,119 windows, 167 tracks, 14 recordings. Ground-truth 4 s path length p10/25/50/75/90 = 3.55 / 4.78 / 6.09 / 7.85 / 10.72 m against net displacement 2.10 / 3.03 / 4.25 / 5.22 / 5.82 m; path much longer than net displacement is jitter in the ground truth.

## Results (test, metres; 20 hypotheses; oracle = hypothesis picked with ground truth)
| predictor | ADE | FDE | err@1 s | err@2 s | err@3 s | err@4 s |
|---|---|---|---|---|---|---|
| Constant velocity | 1.443 [1.30, 1.80] | 2.618 | 0.819 | 1.383 | 1.945 | 2.618 |
| Zero velocity | 2.187 | 4.079 | 1.096 | 2.084 | 3.073 | 4.079 |
| MT pretrained, oracle minADE20 / minFDE20 | 1.146 [0.99, 1.34] | 1.620 | | | | |
| MT pretrained, oracle best-ADE hypothesis per window | 1.146 | 2.014 | 1.010 | 1.054 | 1.259 | 2.014 |
| MT pretrained, mean of 20 | 3.131 | 5.993 | 1.727 | 2.865 | 4.315 | 5.993 |
| MT pretrained, head 0 | 4.757 | 8.979 | 2.074 | 4.528 | 7.011 | 8.979 |
| MT NBA fine-tuned, oracle minADE20 / minFDE20 | 1.200 [1.06, 1.40] | 1.645 | | | | |
| MT NBA fine-tuned, mean of 20 | 3.206 | 6.042 | 1.818 | 2.959 | 4.394 | 6.042 |

Brackets: recording-level bootstrap 95% CI (14 test recordings). Oracle best-of-20 beats constant velocity on 54.6% of test windows; latency 1.68 ms per window (pretrained), 0.09 ms (trajectory-only).

## Reading
- All errors are about 2.5-3x the LiDAR errors. Ground truth and input come from the same noisy camera track, so a large part is measurement noise (constant velocity already errs 0.82 m at 1 s), not model error.
- The oracle best-of-20 is lower than constant velocity (1.15 vs 1.44 m ADE) but the intervals overlap; the mean, median and head 0 are 2-3x worse than constant velocity, as in the LiDAR run. The oracle gain is partly because 20 diverse hypotheses can fit a noisy track; do not read it as better forecasting.
- With neighbours the oracle error falls (1.41 m with none, 1.00 m with five); constant velocity improves less.
- Windows are 21x fewer and biased to smooth, well-detected, continuously visible people; conclusions about the camera source rest on 14 test recordings.
- Overlay: `reports/mtcam_examples_pretrain.png`. Categories on test: straight 568, turn 52, stop 9, near 523 (too few stops for a stop claim).

## Reproduce
```
export PYTHONPATH=src MT_DIR=/home/nail/Noel/social-nav/datasets/scand_stars_aligned/v1_mt_cam
python -m scand_hst.mt.build_windows_cam
CUDA_VISIBLE_DEVICES=0 python -m scand_hst.mt.eval_frozen --model pretrain   # then ft_nba
python src/scand_hst/mt/summarize.py
python -m scand_hst.mt.plot_examples --model pretrain --out reports/mtcam_examples_{model}.png
```
