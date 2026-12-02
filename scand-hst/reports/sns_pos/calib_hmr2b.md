### held-out (leave-one-recording-out) agreement with released SNS positions, raw estimates, tag hmr2b
| model | parameters | median m | p90 m | fwd bias (median) | lat bias (median) | fitted parameters (all data) | parameter spread over folds (sd) |
|---|---|---|---|---|---|---|---|
| fp | current (lidar-fitted h, pitch, yaw) | 0.465 | 1.431 | +0.232 | -0.038 | h, pitch, yaw = 0.9971, 0.0307, -0.0084 | - |
| fp | fit h+pitch+yaw | 0.412 | 1.421 | +0.029 | -0.019 | h, pitch, yaw = 1.0011, 0.0432, -0.0051 | 0.0137, 0.0023, 0.0018 |
| fp | fit pitch+yaw | 0.406 | 1.402 | +0.022 | -0.020 | h, pitch, yaw = 0.9971, 0.0432, -0.0048 | 0.0000, 0.0006, 0.0010 |
| hmr2 | current (k = fx/f_virt, lidar pitch, yaw) | 0.152 | 0.351 | -0.026 | -0.041 | k, pitch, yaw = 0.0249, 0.0307, -0.0084 | - |
| hmr2 | fit k+pitch+yaw | 0.144 | 0.347 | -0.024 | +0.001 | k, pitch, yaw = 0.0250, 0.1274, 0.0007 | 0.0001, 0.0413, 0.0004 |
| hmr2 | fit k only | 0.151 | 0.353 | -0.028 | -0.041 | k, pitch, yaw = 0.0249, 0.0307, -0.0084 | 0.0000, 0.0000, 0.0000 |
| hmr2 | fit pitch+yaw only | 0.141 | 0.347 | -0.029 | +0.000 | k, pitch, yaw = 0.0249, 0.0844, 0.0006 | 0.0000, 0.0075, 0.0004 |