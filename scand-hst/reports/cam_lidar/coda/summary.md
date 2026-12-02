# Detector comparison on 3 contiguous 30 s SCAND windows (rec 101, 129, 34; 892 common scans, 7,448 YOLO person boxes as camera evidence)

## score >= 0.3 (both detectors)

| | CODa-16 PV-RCNN | VoxelNeXt |
|---|---|---|
| evidence boxes found (of 7448) | 6547 (87.9%) | 6292 (84.5%) |
| found by both / only this one / neither | both 5950; only CODa 597; only VoxelNeXt 342; neither 559 | |
| detections in camera FOV <= 15 m supported by a YOLO box | 5837/14793 (39%) | 5713/12494 (46%) |
| detector tracks with >= 5 observed detections (all / camera-supported) | 1248 / 178 | 1338 / 189 |
| camera persons (>= 5 YOLO boxes: 243) with >= 5 matched frames | 214 | 202 |
| ... that keep ONE LiDAR track id for >= 5 matched frames | 195 | 182 |
| id switches along camera persons / matched frames | 588 / 6473 | 676 / 6229 |

detections matched across detectors within 0.75 m: both 40852, CODa only 31697, VoxelNeXt only 17499; centre disagreement on 5950 common person-frames: median 0.076 m, p90 0.231 m

| positions on common person-frames (median / p90 m, fwd bias) vs | foot point | HMR2.0b |
|---|---|---|
| CODa-16 all (n=5948) | 0.36 / 1.43, -0.02 | 0.47 / 1.00, -0.37 |
| CODa-16 <5 (n=1481) | 0.23 / 0.60, +0.03 | 0.38 / 0.64, -0.33 |
| CODa-16 5-8 (n=2801) | 0.35 / 1.08, +0.02 | 0.46 / 0.91, -0.37 |
| CODa-16 8-12 (n=1358) | 0.63 / 1.78, -0.21 | 0.62 / 1.19, -0.44 |
| CODa-16 12+ (n=308) | 1.60 / 4.36, -1.51 | 0.86 / 3.06, -0.48 |
| VoxelNeXt all (n=5948) | 0.37 / 1.42, +0.00 | 0.45 / 1.00, -0.34 |
| VoxelNeXt <5 (n=1542) | 0.25 / 0.65, +0.08 | 0.36 / 0.62, -0.30 |
| VoxelNeXt 5-8 (n=2730) | 0.35 / 1.05, +0.05 | 0.45 / 0.87, -0.35 |
| VoxelNeXt 8-12 (n=1346) | 0.64 / 1.78, -0.21 | 0.61 / 1.22, -0.42 |
| VoxelNeXt 12+ (n=330) | 1.64 / 4.50, -1.46 | 0.88 / 3.37, -0.52 |

## score >= 0.5 (both detectors)

| | CODa-16 PV-RCNN | VoxelNeXt |
|---|---|---|
| evidence boxes found (of 7448) | 6104 (82.0%) | 4926 (66.1%) |
| found by both / only this one / neither | both 4510; only CODa 1594; only VoxelNeXt 416; neither 928 | |
| detections in camera FOV <= 15 m supported by a YOLO box | 5462/12682 (43%) | 4519/7702 (59%) |
| detector tracks with >= 5 observed detections (all / camera-supported) | 974 / 177 | 702 / 152 |
| camera persons (>= 5 YOLO boxes: 243) with >= 5 matched frames | 206 | 179 |
| ... that keep ONE LiDAR track id for >= 5 matched frames | 191 | 158 |
| id switches along camera persons / matched frames | 523 / 6033 | 441 / 4878 |

detections matched across detectors within 0.75 m: both 23299, CODa only 32762, VoxelNeXt only 7314; centre disagreement on 4510 common person-frames: median 0.070 m, p90 0.164 m

| positions on common person-frames (median / p90 m, fwd bias) vs | foot point | HMR2.0b |
|---|---|---|
| CODa-16 all (n=4510) | 0.35 / 1.29, -0.02 | 0.44 / 0.94, -0.34 |
| CODa-16 <5 (n=1028) | 0.22 / 0.54, +0.03 | 0.35 / 0.59, -0.32 |
| CODa-16 5-8 (n=2019) | 0.34 / 0.92, +0.07 | 0.42 / 0.84, -0.33 |
| CODa-16 8-12 (n=1194) | 0.59 / 1.52, -0.24 | 0.60 / 1.09, -0.40 |
| CODa-16 12+ (n=269) | 1.48 / 3.66, -1.44 | 0.80 / 2.05, -0.42 |
| VoxelNeXt all (n=4510) | 0.36 / 1.25, +0.02 | 0.43 / 0.92, -0.31 |
| VoxelNeXt <5 (n=1082) | 0.23 / 0.60, +0.08 | 0.34 / 0.56, -0.29 |
| VoxelNeXt 5-8 (n=1972) | 0.34 / 0.88, +0.09 | 0.41 / 0.80, -0.30 |
| VoxelNeXt 8-12 (n=1187) | 0.61 / 1.50, -0.25 | 0.59 / 1.07, -0.39 |
| VoxelNeXt 12+ (n=269) | 1.45 / 3.18, -1.38 | 0.80 / 1.68, -0.30 |
