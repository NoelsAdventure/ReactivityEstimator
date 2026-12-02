### held-out (leave-one-recording-out) agreement with released SNS positions, raw estimates, tag hmr2a
| model | parameters | median m | p90 m | fwd bias (median) | lat bias (median) | fitted parameters (all data) | parameter spread over folds (sd) |
|---|---|---|---|---|---|---|---|
| fp | current (lidar-fitted h, pitch, yaw) | 0.465 | 1.431 | +0.232 | -0.038 | h, pitch, yaw = 0.9971, 0.0307, -0.0084 | - |
| fp | fit h+pitch+yaw | 0.412 | 1.421 | +0.029 | -0.019 | h, pitch, yaw = 1.0011, 0.0432, -0.0051 | 0.0137, 0.0023, 0.0018 |
| fp | fit pitch+yaw | 0.406 | 1.402 | +0.022 | -0.020 | h, pitch, yaw = 0.9971, 0.0432, -0.0048 | 0.0000, 0.0006, 0.0010 |
| hmr2 | current (k = fx/f_virt, lidar pitch, yaw) | 0.166 | 0.405 | -0.079 | -0.033 | k, pitch, yaw = 0.0249, 0.0307, -0.0084 | - |
| hmr2 | fit k+pitch+yaw | 0.150 | 0.382 | -0.014 | +0.001 | k, pitch, yaw = 0.0253, 0.0406, -0.0000 | 0.0001, 0.0426, 0.0003 |
| hmr2 | fit k only | 0.159 | 0.387 | -0.019 | -0.034 | k, pitch, yaw = 0.0253, 0.0307, -0.0084 | 0.0000, 0.0000, 0.0000 |
| hmr2 | fit pitch+yaw only | 0.158 | 0.405 | -0.081 | -0.002 | k, pitch, yaw = 0.0249, 0.0380, -0.0010 | 0.0000, 0.0024, 0.0004 |