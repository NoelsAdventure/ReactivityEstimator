| model | torso valid | all 17 valid | consensus all (median/p90) | face | torso | limbs | jitter median |
|---|---|---|---|---|---|---|---|
| blaze_lite | 89.0% | 42.1% | 0.017 / 0.109 | 0.015 / 0.059 | 0.015 / 0.123 | 0.020 / 0.143 | 0.085 |
| blaze_full | 87.4% | 30.3% | 0.013 / 0.072 | 0.013 / 0.046 | 0.012 / 0.091 | 0.014 / 0.091 | 0.083 |
| blaze_heavy | 88.2% | 18.6% | 0.010 / 0.054 | 0.011 / 0.041 | 0.010 / 0.077 | 0.010 / 0.060 | 0.085 |
| rtmw3d_x | 97.6% | 85.1% | 0.010 / 0.038 | 0.011 / 0.041 | 0.012 / 0.041 | 0.009 / 0.034 | 0.082 |
| yolo11x_pose | 90.6% | 19.6% | 0.011 / 0.030 | 0.008 / 0.020 | 0.011 / 0.033 | 0.011 / 0.032 | 0.081 |
| vitpose_plus_large | 98.9% | 89.7% | 0.010 / 0.038 | 0.012 / 0.043 | 0.012 / 0.041 | 0.008 / 0.028 | 0.082 |
| hmr2_0b | 100.0% | 100.0% | 0.011 / 0.033 | 0.010 / 0.034 | 0.016 / 0.036 | 0.010 / 0.030 | 0.081 |

orientation from 3D joints, moving people (speed>=0.5 m/s, n=1921): angle to walking direction
| model | body valid | body median deg | body within45 | body flipped (>90) | head valid | head median deg | head within45 | head flipped |
|---|---|---|---|---|---|---|---|---|
| blaze_lite | 89% | 20 | 78% | 14% | 89% | 20 | 79% | 14% |
| blaze_full | 87% | 19 | 84% | 9% | 87% | 18 | 80% | 9% |
| blaze_heavy | 88% | 17 | 87% | 7% | 87% | 16 | 84% | 9% |
| rtmw3d_x | 98% | 9 | 91% | 4% | 95% | 9 | 89% | 5% |
| hmr2_0b | 100% | 15 | 92% | 2% | 100% | 18 | 83% | 3% |

body-yaw agreement between models (median deg / within 30):
  blaze_lite|rtmw3d_x: 24.8 / 56% (n=2368)
  blaze_lite|hmr2_0b: 8.9 / 79% (n=2387)
  blaze_full|blaze_lite: 7.9 / 86% (n=2327)
  blaze_full|blaze_heavy: 6.6 / 89% (n=2315)
  blaze_full|rtmw3d_x: 24.3 / 58% (n=2327)
  blaze_full|hmr2_0b: 8.0 / 85% (n=2345)
  blaze_heavy|blaze_lite: 8.3 / 85% (n=2347)
  blaze_heavy|rtmw3d_x: 19.8 / 64% (n=2346)
  blaze_heavy|hmr2_0b: 6.3 / 88% (n=2366)
  hmr2_0b|rtmw3d_x: 18.3 / 70% (n=2619)
head-yaw agreement between models:
  blaze_lite|rtmw3d_x: 23.4 / 58% (n=2350)
  blaze_lite|hmr2_0b: 13.4 / 73% (n=2394)
  blaze_full|blaze_lite: 9.4 / 84% (n=2326)
  blaze_full|blaze_heavy: 9.0 / 87% (n=2275)
  blaze_full|rtmw3d_x: 22.2 / 59% (n=2303)
  blaze_full|hmr2_0b: 10.8 / 80% (n=2340)
  blaze_heavy|blaze_lite: 10.1 / 83% (n=2309)
  blaze_heavy|rtmw3d_x: 17.3 / 66% (n=2290)
  blaze_heavy|hmr2_0b: 8.6 / 83% (n=2322)
  hmr2_0b|rtmw3d_x: 20.4 / 62% (n=2559)

pairwise 2D (median, box-height units): rtmw3d_x|vitpose_plus_large=0.009, vitpose_plus_large|yolo11x_pose=0.010, blaze_full|blaze_heavy=0.011, hmr2_0b|vitpose_plus_large=0.011, rtmw3d_x|yolo11x_pose=0.011, hmr2_0b|rtmw3d_x=0.013 ... largest: blaze_lite|vitpose_plus_large=0.022, blaze_lite|hmr2_0b=0.022, blaze_lite|rtmw3d_x=0.021, blaze_lite|yolo11x_pose=0.020
## Orientation proxy by walking direction (median deg error to walking direction; (share flipped > 90 deg))
moving frames 1921: {'away': 843, 'toward': 949, 'crossing': 129}
baselines: {"always_facing_away": {"all": 131.0, "away": 8.0, "toward": 171.0, "crossing": 110.0}, "always_facing_toward": {"all": 49.0, "away": 172.0, "toward": 9.0, "crossing": 70.0}, "random_yaw": {"all": 92.0, "away": 93.0, "toward": 90.0, "crossing": 106.0}}

| model signal | all | away | toward | crossing |
|---|---|---|---|---|
| blaze_lite_body | 20 | 29 (30%) | 16 (1%) | 25 (5%) |
| blaze_lite_head | 20 | 26 (29%) | 16 (2%) | 27 (5%) |
| blaze_full_body | 19 | 25 (18%) | 16 (1%) | 21 (5%) |
| blaze_full_head | 18 | 22 (18%) | 15 (1%) | 25 (6%) |
| blaze_heavy_body | 17 | 16 (14%) | 17 (1%) | 19 (7%) |
| blaze_heavy_head | 16 | 21 (17%) | 13 (1%) | 27 (8%) |
| rtmw3d_x_body | 9 | 8 (2%) | 9 (4%) | 60 (25%) |
| rtmw3d_x_head | 9 | 8 (2%) | 9 (6%) | 60 (24%) |
| hmr2_0b_body | 15 | 14 (2%) | 15 (2%) | 22 (9%) |
| hmr2_0b_head | 18 | 24 (4%) | 13 (2%) | 31 (9%) |
| hmr2_smpl_global_orient_body | 13 | 12 (1%) | 14 (2%) | 26 (9%) |
| hmr2_smpl_head_rot_head | 18 | 24 (4%) | 12 (2%) | 30 (9%) |