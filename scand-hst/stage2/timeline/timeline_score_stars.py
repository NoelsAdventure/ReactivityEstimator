"""Same as timeline_score.py / timeline_extra_score.py but with the retrained STARS encoder (stars_release_m, 3 seeds) + P3 probe (rule-v2 labels, 3 heads). Needs abl_embed.py stars on timeline_filled and timeline_extra.
Writes stage2a/timeline_filled/scores_stars.csv and stage2a/timeline_extra/scores_stars.csv. Usage: CUDA_VISIBLE_DEVICES=3 python stage2/timeline/timeline_score_stars.py (venv scand-hst, PYTHONPATH=src)"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(_SELF.parents[1])); os.environ.setdefault("SNS_DIR", "sns_native_all_filled")
import all399_eval as A
from common import OUT
for d in ("timeline_filled", "timeline_extra"):
    S = []
    for s in range(3):
        run = f"stars_release_m_s{s}"; hl = np.load(OUT / run / f"human_latents_{d}.npy"); lat = np.load(OUT / run / "latents.npz")
        for h in range(3):
            lin, _ = A.fit_probe_k(lat["train"], A.Y["person"]["train"], lat["dev"], A.Y["person"]["dev"], h, 2); S.append(A.pred_k(lin, hl)[:, 1])
    w = pd.read_csv(OUT / d / "windows.csv"); S = np.stack(S); w["p_avoid"] = S.mean(0); w["p_std"] = S.std(0); w.to_csv(OUT / d / "scores_stars.csv", index=False); print(d, len(w), "mean", w.p_avoid.mean().round(3), "max", w.p_avoid.max().round(2))
