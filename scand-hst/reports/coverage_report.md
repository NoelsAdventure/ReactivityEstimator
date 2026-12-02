# Pilot coverage (expected-visible person-frames only)

Counts are person-frames where the supplied position projects into the image (STARS) or a released box exists (SNS).

| episode_id     |   person_id |   n_expected |   track |   pose |   head_ear_only |   head |   body |
|:---------------|------------:|-------------:|--------:|-------:|----------------:|-------:|-------:|
| 101_Spot_1_155 |           1 |            5 |       5 |      5 |               5 |      4 |      5 |
| 101_Spot_1_155 |           2 |           10 |      10 |     10 |              10 |      0 |     10 |
| 101_Spot_1_155 |           3 |           10 |      10 |     10 |              10 |      6 |     10 |
| 101_Spot_1_155 |           4 |           10 |      10 |      9 |               9 |      1 |      9 |
| 67_Spot_0_200  |          78 |           26 |      24 |     18 |              18 |      6 |     18 |
| 67_Spot_0_200  |          80 |           20 |      10 |      4 |               4 |      2 |      4 |

By robot-frame distance (x, metres):

| robot_frame_x   |   n |    track |     pose |     head |     body |
|:----------------|----:|---------:|---------:|---------:|---------:|
| (0, 3]          |  21 | 0.904762 | 0.619048 | 0.047619 | 0.619048 |
| (3, 6]          |  58 | 0.827586 | 0.706897 | 0.293103 | 0.706897 |
| (6, 10]         |   2 | 1        | 1        | 0.5      | 1        |
