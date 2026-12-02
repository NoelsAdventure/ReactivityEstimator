### raw
| set | method | people | obs | median m | p90 m | fwd bias (median/mean) | lat bias (median/mean) |
|---|---|---|---|---|---|---|---|
| all valid | foot point (SNS boxes) | 399 | 2681 | 0.46 | 1.43 | +0.23 / +0.44 | -0.04 / -0.12 |
| bottom visible | foot point (SNS boxes) | 391 | 2499 | 0.47 | 1.50 | +0.23 / +0.45 | -0.03 / -0.13 |
| all valid | HMR2.0b (SNS boxes) | 399 | 2683 | 0.15 | 0.35 | -0.03 / -0.02 | -0.04 / -0.04 |
| bottom visible | HMR2.0b (SNS boxes) | 391 | 2501 | 0.15 | 0.35 | -0.02 / -0.01 | -0.04 / -0.04 |
| all valid (cached) | YOLO12m+ByteTrack (cached) | 341 | 801 | 0.42 | 1.30 | +0.22 / +0.32 | -0.04 / -0.09 |
| same boxes, shared obs | foot point (SNS boxes) | 399 | 2681 | 0.46 | 1.43 | +0.23 / +0.44 | -0.04 / -0.12 |
| same boxes, shared obs | HMR2.0b (SNS boxes) | 399 | 2681 | 0.15 | 0.35 | -0.03 / -0.02 | -0.04 / -0.04 |
| same boxes, shared, bottom visible | foot point (SNS boxes) | 391 | 2499 | 0.47 | 1.50 | +0.23 / +0.45 | -0.03 / -0.13 |
| same boxes, shared, bottom visible | HMR2.0b (SNS boxes) | 391 | 2499 | 0.15 | 0.35 | -0.02 / -0.01 | -0.04 / -0.04 |
| three-way common | foot point (SNS boxes) | 341 | 801 | 0.43 | 1.37 | +0.23 / +0.40 | -0.03 / -0.09 |
| three-way common | HMR2.0b (SNS boxes) | 341 | 801 | 0.15 | 0.34 | -0.03 / -0.02 | -0.04 / -0.04 |
| three-way common | YOLO12m+ByteTrack (cached) | 341 | 801 | 0.42 | 1.30 | +0.22 / +0.32 | -0.04 / -0.09 |

paired (HMR2 error minus foot-point error), same boxes, shared obs: n=2681, median diff -0.296 m, HMR2 closer in 85% of observations, clip-bootstrap 95% [-0.348, -0.257] m
paired (HMR2 error minus foot-point error), shared, bottom visible: n=2499, median diff -0.303 m, HMR2 closer in 85% of observations, clip-bootstrap 95% [-0.362, -0.262] m
paired (HMR2 error minus foot-point error), three-way common: n=801, median diff -0.264 m, HMR2 closer in 84% of observations, clip-bootstrap 95% [-0.336, -0.209] m

### smoothed
| set | method | people | obs | median m | p90 m | fwd bias (median/mean) | lat bias (median/mean) |
|---|---|---|---|---|---|---|---|
| all valid | foot point (SNS boxes) | 399 | 2681 | 0.42 | 1.33 | +0.24 / +0.43 | -0.04 / -0.12 |
| bottom visible | foot point (SNS boxes) | 391 | 2499 | 0.43 | 1.40 | +0.24 / +0.44 | -0.04 / -0.13 |
| all valid | HMR2.0b (SNS boxes) | 399 | 2683 | 0.12 | 0.26 | -0.03 / -0.02 | -0.04 / -0.04 |
| bottom visible | HMR2.0b (SNS boxes) | 391 | 2501 | 0.12 | 0.26 | -0.02 / -0.02 | -0.04 / -0.04 |
| all valid (cached) | YOLO12m+ByteTrack (cached) | 341 | 801 | 0.42 | 1.25 | +0.22 / +0.32 | -0.04 / -0.09 |
| same boxes, shared obs | foot point (SNS boxes) | 399 | 2681 | 0.42 | 1.33 | +0.24 / +0.43 | -0.04 / -0.12 |
| same boxes, shared obs | HMR2.0b (SNS boxes) | 399 | 2681 | 0.12 | 0.26 | -0.03 / -0.02 | -0.04 / -0.04 |
| same boxes, shared, bottom visible | foot point (SNS boxes) | 391 | 2499 | 0.43 | 1.40 | +0.24 / +0.44 | -0.04 / -0.13 |
| same boxes, shared, bottom visible | HMR2.0b (SNS boxes) | 391 | 2499 | 0.12 | 0.26 | -0.02 / -0.02 | -0.04 / -0.04 |
| three-way common | foot point (SNS boxes) | 341 | 801 | 0.40 | 1.21 | +0.23 / +0.38 | -0.03 / -0.07 |
| three-way common | HMR2.0b (SNS boxes) | 341 | 801 | 0.13 | 0.25 | -0.03 / -0.02 | -0.04 / -0.04 |
| three-way common | YOLO12m+ByteTrack (cached) | 341 | 801 | 0.42 | 1.25 | +0.22 / +0.32 | -0.04 / -0.09 |

paired (HMR2 error minus foot-point error), same boxes, shared obs: n=2681, median diff -0.296 m, HMR2 closer in 88% of observations, clip-bootstrap 95% [-0.346, -0.257] m
paired (HMR2 error minus foot-point error), shared, bottom visible: n=2499, median diff -0.299 m, HMR2 closer in 88% of observations, clip-bootstrap 95% [-0.360, -0.260] m
paired (HMR2 error minus foot-point error), three-way common: n=801, median diff -0.274 m, HMR2 closer in 87% of observations, clip-bootstrap 95% [-0.358, -0.213] m
