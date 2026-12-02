rows compared: 2673 (10 fallback rows excluded)

| model | torso valid SNS box / ViTDet box | joint shift median / p90 / p99 (box heights) | body yaw change median / p90 / >30 deg | head yaw change median / p90 / >30 deg |
|---|---|---|---|---|
| blaze_lite | 89.2% / 88.9% | 0.0063 / 0.0339 / 0.1744 | 2.7 / 20.0 / 7.5% | 2.9 / 21.2 / 7.7% |
| blaze_full | 87.6% / 88.0% | 0.0048 / 0.0215 / 0.1258 | 2.1 / 11.3 / 4.4% | 2.4 / 13.5 / 4.9% |
| blaze_heavy | 88.4% / 88.5% | 0.0038 / 0.0161 / 0.1319 | 1.9 / 10.0 / 4.0% | 2.0 / 10.4 / 3.7% |
| rtmw3d_x | 97.7% / 97.6% | 0.0017 / 0.0054 / 0.0355 | 0.0 / 0.0 / 1.0% | 0.0 / 0.1 / 1.0% |
| yolo11x_pose | 90.8% / 90.6% | 0.0019 / 0.0085 / 0.0287 | - | - |
| vitpose_plus_large | 98.9% / 98.9% | 0.0014 / 0.0043 / 0.0143 | - | - |
| hmr2_0b | 100.0% / 100.0% | 0.0014 / 0.0043 / 0.0184 | 0.3 / 1.1 / 0.1% | 0.7 / 2.5 / 0.1% |

orientation proxy (median deg to walking direction; crossing split (flipped share)): SNS box vs ViTDet-H box
| signal | all SNS / ViTDet | crossing SNS / ViTDet |
|---|---|---|
| blaze_lite_body | 20 / 21 | 25 (5%) / 26 (5%) |
| blaze_lite_head | 20 / 20 | 27 (5%) / 25 (5%) |
| blaze_full_body | 19 / 19 | 21 (5%) / 21 (5%) |
| blaze_full_head | 18 / 18 | 25 (6%) / 21 (5%) |
| blaze_heavy_body | 17 / 16 | 19 (7%) / 19 (9%) |
| blaze_heavy_head | 16 / 16 | 27 (8%) / 28 (9%) |
| rtmw3d_x_body | 9 / 9 | 60 (25%) / 60 (25%) |
| rtmw3d_x_head | 9 / 9 | 60 (24%) / 60 (25%) |
| hmr2_0b_body | 15 / 15 | 22 (9%) / 22 (9%) |
| hmr2_0b_head | 18 / 18 | 31 (9%) / 33 (9%) |
| hmr2_smpl_global_orient_body | 13 / 13 | 26 (9%) / 25 (9%) |
| hmr2_smpl_head_rot_head | 18 / 18 | 30 (9%) / 30 (9%) |