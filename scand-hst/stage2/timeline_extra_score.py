"""P(avoid) for the unlabelled people (same probe machinery as timeline_score.py). Usage: python stage2/timeline_extra_score.py"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent)); os.environ.setdefault("SNS_DIR", "sns_native_all_filled")
import all399_eval as A
from common import OUT
S = []
for s in range(3):
    run = f"hybrid_release_m_s{s}"; hl = np.load(OUT / run / "human_latents_timeline_extra.npy"); lat = np.load(OUT / run / "latents.npz")
    for h in range(3): lin, _ = A.fit_probe_k(lat["train"], A.Y["person"]["train"], lat["dev"], A.Y["person"]["dev"], h, 2); S.append(A.pred_k(lin, hl)[:, 1])
w = pd.read_csv(OUT / "timeline_extra/windows.csv"); S = np.stack(S); w["p_avoid"] = S.mean(0); w["p_std"] = S.std(0); w.to_csv(OUT / "timeline_extra/scores.csv", index=False); print(len(w), "scored; mean", w.p_avoid.mean().round(3), "max", w.p_avoid.max().round(3), "share>0.3", (w.p_avoid > 0.3).mean().round(3))
