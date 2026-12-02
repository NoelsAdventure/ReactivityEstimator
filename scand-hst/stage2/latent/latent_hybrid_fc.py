"""Hybrid vs Hybrid + HST forecast latents (full train+dev nodes, PCA). Rows: robot-person (STARS labels), person-robot (rule-v2). seed 0 of both."""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import os, sys
from pathlib import Path
os.environ.setdefault("SNS_DIR", "sns_native_all_filled")
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
sys.path.insert(0, str(_SELF.parents[1]))
from common import OUT
import all399_eval as A
FC = OUT.parent.parent / "v1_stage2_fc/stage2a"
ld = lambda d, r: np.vstack([np.load(d / r / "latents.npz")[s] for s in ("train", "dev")])
panels = [("Hybrid", ld(OUT, "hybrid_release_m_s0")), ("Hybrid + HST forecast", ld(FC, "hybrid_fc_s0"))]
y = np.concatenate([A.Y["robot"]["train"], A.Y["robot"]["dev"]]).astype(int)
ya = np.where(np.concatenate([A.Y["person"]["train"], A.Y["person"]["dev"]]) == 1, 0, 4)
CL = ["avoid", "follow", "overtake", "yield", "not consider"]; COL = ["#d55e00", "#0072b2", "#009e73", "#cc79a7", "#9a9a9a"]
E = {n: PCA(2, random_state=42).fit_transform(z) for n, z in panels}
f, ax = plt.subplots(2, 2, figsize=(14, 14))
for r_, (dn, yy) in enumerate([("robot-person", y), ("person-robot", ya)]):
    for a, (nm, z) in zip(ax[r_], panels):
        for c in (4, 3, 2, 1, 0):
            if (yy == c).any(): a.scatter(*E[nm][yy == c].T, c=COL[c], edgecolor="none", s=3 if c == 4 else (6 if c < 2 else 28), alpha=.7 if c == 4 else 1)
        a.set_xticks([]); a.set_yticks([]); a.set_title(f"{nm} · Heuristic · {dn}", fontsize=15, pad=22)
        a.text(0, 1.012, "n = " + ", ".join(f"{(yy == c).sum()} {('not avoid' if dn == 'person-robot' and c == 4 else CL[c])}" for c in range(5) if (yy == c).any()), transform=a.transAxes, fontsize=9.5, va="bottom")
        s = silhouette_score(z, yy); print(nm, dn, round(s, 3))
        a.text(0.985, 0.02, f"silhouette {s:.2f}", transform=a.transAxes, fontsize=13, ha="right", fontweight="bold", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#bbb", alpha=.9), zorder=10)
f.legend(handles=[Line2D([], [], marker="o", ls="", color=COL[c], label=CL[c], markersize=7) for c in range(5)], loc="lower center", ncol=5, frameon=False, fontsize=13)
f.tight_layout(rect=(0, 0.04, 1, 1)); o = Path("reports/latent_figures/hybrid_vs_hybrid_forecast_pca.png"); f.savefig(o, dpi=110); print(o)
