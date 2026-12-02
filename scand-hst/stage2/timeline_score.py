"""Step 3: P(avoid) per person-window = hybrid encoder (3 seeds) + P3 probe (rule-v2 labels, 3 head seeds), mean over the 9 combinations (std kept). Also scores the survey windows the same way for the reproduction check.
Usage: SNS_DIR=sns_native_all_filled python stage2/timeline_score.py   (after abl_embed.py on timeline_filled; env.sh venv)"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
os.environ.setdefault("SNS_DIR", "sns_native_all_filled")
import all399_eval as A
from common import OUT

def score(lat_name):
    S = []
    for s in range(3):
        run = f"hybrid_release_m_s{s}"; hl = np.load(OUT / run / f"human_latents_{lat_name}.npy"); lat = np.load(OUT / run / "latents.npz")
        for h in range(3):
            lin, _ = A.fit_probe_k(lat["train"], A.Y["person"]["train"], lat["dev"], A.Y["person"]["dev"], h, 2); S.append(A.pred_k(lin, hl)[:, 1])
    return np.stack(S)

tl = score("timeline_filled"); w = pd.read_csv(OUT / "timeline_filled/windows.csv"); w["p_avoid"] = tl.mean(0); w["p_std"] = tl.std(0); w.to_csv(OUT / "timeline_filled/scores.csv", index=False)
sv = score("sns_native_all_filled"); m = pd.read_csv(OUT / "sns_native_all_filled/people.csv"); m["p_avoid"] = sv.mean(0); m.to_csv(OUT / "timeline_filled/survey_scores.csv", index=False)
print("windows scored", len(w), "| survey AUROC (avoid)", round(A.H.auroc((m.person_action_label.values == 0).astype(int), m.p_avoid.values), 3))
