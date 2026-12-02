| input | r2p bal.acc (3 cls, chance .33) | r2p macro-F1 | r2p avoid AUROC | p2r AUROC | p2r F1 (avoid) |
|---|---|---|---|---|---|
| STARS (retrained, robot in graph) | 0.887 | 0.797 | 0.950 | 0.954 | 0.690 |
| Hybrid (STARS + cues) | 0.893 | 0.788 | 0.954 | 0.954 | 0.671 |
| Robot-relative features | 0.837 | 0.681 | 0.924 | 0.945 | 0.629 |
| Camera cues (body/head heading) | 0.623 | 0.326 | 0.772 | 0.709 | 0.321 |
| Robot + camera cues | 0.836 | 0.682 | 0.924 | 0.944 | 0.624 |
| MT-traj latent | 0.490 | 0.379 | 0.623 | 0.621 | 0.272 |
| MT-pose latent | 0.593 | 0.449 | 0.759 | 0.748 | 0.383 |
| MT-traj + robot | 0.793 | 0.672 | 0.900 | 0.931 | 0.621 |
| MT-pose + robot | 0.789 | 0.668 | 0.903 | 0.929 | 0.608 |
| MT-pose + robot + camera cues | 0.781 | 0.668 | 0.903 | 0.928 | 0.605 |
