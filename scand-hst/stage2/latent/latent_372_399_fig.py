"""Redraw the released-STARS-encoder PCA for Survey 372 (STARS eval file) and Survey 399 (SNS) from reports/latent_372_399.npz (made by latent_372_399.py). Robot-person labels only: the 372 file has no person-robot labels.
Row 1 own PCA per set, row 2 one shared PCA. Output reports/latent_figures/stars_survey372_399_pca.png. Usage: python stage2/latent/latent_372_399_fig.py (venv scand-hst)"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
R = _SELF.parents[2] / "reports"; d = np.load(R / "latent_372_399.npz"); CL = ["avoid", "follow", "overtake", "yield", "not consider"]; COL = ["#d55e00", "#0072b2", "#009e73", "#cc79a7", "#9a9a9a"]
sets = [("Survey 372", d["Z372"], d["Y372"]), ("Survey 399", d["Z399"], d["Y399"])]; U = PCA(2, random_state=42).fit(np.vstack([d["Z372"], d["Z399"]]))
f, ax = plt.subplots(2, 2, figsize=(12, 11.5))
for r in range(2):
    for j, (nm, Z, Y) in enumerate(sets):
        e = PCA(2, random_state=42).fit_transform(Z) if r == 0 else U.transform(Z); A = ax[r, j]
        for c in (4, 3, 2, 1, 0):
            if (Y == c).any(): A.scatter(*e[Y == c].T, s=(10 if c == 4 else 24), c=COL[c], alpha=(.35 if c == 4 else .85), edgecolor="none", zorder=(1 if c == 4 else 3))
        A.set_xticks([]); A.set_yticks([]); A.set_title(f"{nm} · robot-person · {len(np.unique(Y))} classes" + (" (own PCA)" if r == 0 else " (shared PCA)"), fontsize=15, loc="left", pad=24); A.text(0, 1.012, "n = " + ", ".join(f"{(Y == c).sum()} {CL[c]}" for c in range(5) if (Y == c).any()), transform=A.transAxes, fontsize=12.5, va="bottom")
f.legend(handles=[Line2D([], [], marker="o", ls="", color=COL[c], label=CL[c], markersize=7) for c in range(5)], loc="lower center", ncol=5, frameon=False, fontsize=16, markerscale=1.6, handletextpad=0.3, columnspacing=1.6)
f.tight_layout(rect=(0, 0.06, 1, 1)); o = R / "latent_figures/stars_survey372_399_pca.png"; f.savefig(o, dpi=110); print(o)
