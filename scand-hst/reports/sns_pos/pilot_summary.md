### raw
| set | method | people | obs | median m | p90 m | fwd bias (median/mean) | lat bias (median/mean) |
|---|---|---|---|---|---|---|---|
| all valid | foot point (SNS boxes) | 4 | 35 | 0.21 | 0.81 | +0.15 / +0.19 | -0.04 / -0.08 |
| bottom visible | foot point (SNS boxes) | 4 | 27 | 0.18 | 0.58 | +0.09 / +0.07 | -0.01 / -0.01 |
| all valid | HMR2.0b (SNS boxes) | 4 | 35 | 0.13 | 0.29 | -0.03 / -0.00 | -0.05 / -0.05 |
| bottom visible | HMR2.0b (SNS boxes) | 4 | 27 | 0.13 | 0.28 | -0.02 / -0.01 | -0.04 / -0.05 |
| all valid (cached) | YOLO12m+ByteTrack (cached) | 4 | 14 | 0.19 | 0.87 | +0.13 / +0.13 | -0.03 / -0.04 |
| same boxes, shared obs | foot point (SNS boxes) | 4 | 35 | 0.21 | 0.81 | +0.15 / +0.19 | -0.04 / -0.08 |
| same boxes, shared obs | HMR2.0b (SNS boxes) | 4 | 35 | 0.13 | 0.29 | -0.03 / -0.00 | -0.05 / -0.05 |
| same boxes, shared, bottom visible | foot point (SNS boxes) | 4 | 27 | 0.18 | 0.58 | +0.09 / +0.07 | -0.01 / -0.01 |
| same boxes, shared, bottom visible | HMR2.0b (SNS boxes) | 4 | 27 | 0.13 | 0.28 | -0.02 / -0.01 | -0.04 / -0.05 |
| three-way common | foot point (SNS boxes) | 4 | 14 | 0.21 | 0.82 | +0.12 / +0.12 | -0.01 / -0.03 |
| three-way common | HMR2.0b (SNS boxes) | 4 | 14 | 0.13 | 0.30 | -0.08 / -0.06 | -0.03 / -0.04 |
| three-way common | YOLO12m+ByteTrack (cached) | 4 | 14 | 0.19 | 0.87 | +0.13 / +0.13 | -0.03 / -0.04 |

paired (HMR2 error minus foot-point error), same boxes, shared obs: n=35, median diff -0.068 m, HMR2 closer in 69% of observations, clip-bootstrap 95% [-0.068, -0.068] m
paired (HMR2 error minus foot-point error), shared, bottom visible: n=27, median diff -0.060 m, HMR2 closer in 63% of observations, clip-bootstrap 95% [-0.060, -0.060] m
paired (HMR2 error minus foot-point error), three-way common: n=14, median diff -0.073 m, HMR2 closer in 64% of observations, clip-bootstrap 95% [-0.073, -0.073] m

### smoothed
| set | method | people | obs | median m | p90 m | fwd bias (median/mean) | lat bias (median/mean) |
|---|---|---|---|---|---|---|---|
| all valid | foot point (SNS boxes) | 4 | 35 | 0.16 | 0.63 | +0.14 / +0.18 | -0.01 / -0.09 |
| bottom visible | foot point (SNS boxes) | 4 | 27 | 0.13 | 0.30 | +0.11 / +0.07 | -0.00 / -0.01 |
| all valid | HMR2.0b (SNS boxes) | 4 | 35 | 0.12 | 0.18 | -0.02 / -0.00 | -0.05 / -0.05 |
| bottom visible | HMR2.0b (SNS boxes) | 4 | 27 | 0.11 | 0.18 | -0.02 / +0.00 | -0.04 / -0.05 |
| all valid (cached) | YOLO12m+ByteTrack (cached) | 4 | 14 | 0.15 | 0.87 | +0.11 / +0.13 | -0.02 / -0.04 |
| same boxes, shared obs | foot point (SNS boxes) | 4 | 35 | 0.16 | 0.63 | +0.14 / +0.18 | -0.01 / -0.09 |
| same boxes, shared obs | HMR2.0b (SNS boxes) | 4 | 35 | 0.12 | 0.18 | -0.02 / -0.00 | -0.05 / -0.05 |
| same boxes, shared, bottom visible | foot point (SNS boxes) | 4 | 27 | 0.13 | 0.30 | +0.11 / +0.07 | -0.00 / -0.01 |
| same boxes, shared, bottom visible | HMR2.0b (SNS boxes) | 4 | 27 | 0.11 | 0.18 | -0.02 / +0.00 | -0.04 / -0.05 |
| three-way common | foot point (SNS boxes) | 4 | 14 | 0.13 | 0.30 | +0.12 / +0.15 | -0.00 / -0.05 |
| three-way common | HMR2.0b (SNS boxes) | 4 | 14 | 0.12 | 0.18 | -0.07 / -0.03 | -0.04 / -0.05 |
| three-way common | YOLO12m+ByteTrack (cached) | 4 | 14 | 0.15 | 0.87 | +0.11 / +0.13 | -0.02 / -0.04 |

paired (HMR2 error minus foot-point error), same boxes, shared obs: n=35, median diff -0.040 m, HMR2 closer in 71% of observations, clip-bootstrap 95% [-0.040, -0.040] m
paired (HMR2 error minus foot-point error), shared, bottom visible: n=27, median diff -0.028 m, HMR2 closer in 67% of observations, clip-bootstrap 95% [-0.028, -0.028] m
paired (HMR2 error minus foot-point error), three-way common: n=14, median diff -0.023 m, HMR2 closer in 57% of observations, clip-bootstrap 95% [-0.023, -0.023] m
