100 recordings, 14467 paired camera tracks, 412493 paired observations; median |dt| 25.6 ms, median pairing IoU 0.67
coverage of paired observations: foot point valid 99.7% (cut-off box bottoms 0.2%), HMR2 100.0%, common 99.7%

| LiDAR range m | obs | coverage fp / HMR2 | common n | fp median / p90 | HMR2 median / p90 | fp fwd / lat bias | HMR2 fwd / lat bias | HMR2 closer (share, boot 95% of median diff) |
|---|---|---|---|---|---|---|---|---|
| <3 | 31113 | 98% / 100% | 30444 | 0.23 / 0.52 | 0.30 / 0.51 | +0.01 / +0.05 | -0.26 / +0.02 | 39% (+0.05 [+0.03, +0.07]) |
| 3-5 | 79690 | 100% / 100% | 79581 | 0.31 / 0.82 | 0.32 / 0.61 | +0.13 / +0.04 | -0.26 / +0.02 | 51% (-0.01 [-0.03, +0.01]) |
| 5-8 | 120617 | 100% / 100% | 120384 | 0.44 / 1.34 | 0.38 / 0.80 | +0.14 / +0.03 | -0.22 / +0.02 | 57% (-0.06 [-0.08, -0.05]) |
| 8-12 | 131651 | 100% / 100% | 131451 | 0.75 / 2.11 | 0.52 / 1.16 | -0.37 / +0.00 | -0.08 / +0.02 | 63% (-0.21 [-0.26, -0.16]) |
| 12-16 | 48656 | 100% / 100% | 48590 | 1.58 / 3.39 | 0.61 / 1.38 | -1.33 / -0.06 | -0.28 / +0.02 | 79% (-0.91 [-0.99, -0.84]) |
| 16+ | 766 | 99% / 100% | 759 | 2.67 / 5.92 | 1.71 / 3.00 | -2.22 / -0.39 | -1.56 / -0.19 | 72% (-1.02 [-1.41, -0.75]) |
| all | 412493 | 100% / 100% | 411209 | 0.50 / 1.98 | 0.41 / 0.98 | -0.02 / +0.01 | -0.22 / +0.02 | 59% (-0.09 [-0.12, -0.07]) |

each method on all of its own valid observations: fp n=411209 median 0.50 p90 1.98; HMR2 n=412493 median 0.41 p90 0.98
strict pairs (IoU >= 0.5): fp 0.45/1.72, HMR2 0.39/0.92 (n=342663)
leave-one-recording-out constant offset removed (common subset): fp 0.50/1.97, HMR2 0.34/1.00