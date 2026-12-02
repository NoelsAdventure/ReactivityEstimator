"""Hybrid (retrained, seed 0) 2x2 PCA with 'Survey 372'. The hybrid needs absolute trajectories, which the STARS eval file (372 people) does not contain (only robot-relative poses), so it cannot be embedded directly.
Instead: the 246 of the 372 people matched by position (label_compare2.py, error < 0.5 m) to an SNS person; their hybrid latent is that SNS person's latent. Robot-person label = the label stored in the 372 file; person-robot label = the matched SNS person's person-action label.
Top row 'Heuristic' = full train+dev as in latent_2x2_full.py. Output reports/latent_figures/hybrid_2x2_pca_survey372.png. Usage: python stage2/latent/latent_hybrid372.py (venv scand-hst)"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import os, sys; from pathlib import Path
os.environ["SNS_DIR"] = "sns_native_all_filled"; sys.path.insert(0, str(_SELF.parents[1]))
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from common import OUT
from sklearn.manifold import TSNE
_M = os.environ.get("METHOD", "pca")   # pca | tsne (STARS recipe: perplexity min(30,max(5,n/3)), seed 42, 1000 iters)
red = lambda z: TSNE(2, random_state=42, perplexity=min(30., max(5., len(z) / 3.)), max_iter=1000).fit_transform(z) if _M == "tsne" else PCA(2, random_state=42).fit_transform(z)

from sklearn.metrics import silhouette_score
def sil_txt(z, y):   # silhouette in the full latent space over labelled nodes (class 5 = no match is excluded)
    k = y != 5; return f"silhouette {silhouette_score(z[k], y[k]):.2f}" if len(np.unique(y[k])) > 1 else "silhouette n/a"

import all399_eval as A
R = _SELF.parents[2] / "reports"; run = "hybrid_release_m_s0"; CL = ["avoid", "follow", "overtake", "yield", "not consider"]; COL = ["#d55e00", "#0072b2", "#009e73", "#cc79a7", "#9a9a9a"]
lat = np.load(OUT / run / "latents.npz"); zt = np.vstack([lat["train"], lat["dev"]]); yr_t = np.concatenate([A.Y["robot"]["train"], A.Y["robot"]["dev"]]).astype(int); yp_t = np.where(np.concatenate([A.Y["person"]["train"], A.Y["person"]["dev"]]) == 1, 0, 4)
meta = pd.read_csv(OUT / "sns_native_all_filled/people.csv"); hl = np.load(OUT / run / "human_latents_sns_native_all_filled.npy").reshape(len(meta), -1); idx = {(c, int(p)): i for i, (c, p) in enumerate(zip(meta["clip"], meta.person))}
pm = pd.read_csv(R / "label_compare2_people.csv"); pm = pm[pm.err < 0.5]; ii = np.array([idx[(c, int(p))] for c, p in zip(pm["clip"], pm.person)]); print("matched people", len(ii), "distinct SNS people", len(set(ii)))
zs = hl[ii]; yr_s = pm.h5_label.values.astype(int); yp_s = meta.person_action_label.values[ii].astype(int)
rows = [("Heuristic", zt, yr_t, yp_t, ""), ("Survey 372", zs, yr_s, yp_s, f" · {len(ii)} of 372 matched")]; f, ax = plt.subplots(2, 2, figsize=(13, 11.5))
for i, (nm, z, yr, yp, extra) in enumerate(rows):
    e = red(z)
    for j, (y, dn) in enumerate(((yr, "robot-person"), (yp, "person-robot"))):
        A_ = ax[i, j]; big = len(y) > 3000
        for c in (4, 3, 2, 1, 0):
            if (y == c).any(): A_.scatter(*e[y == c].T, s=((4 if big else 10) if c == 4 else (7 if big else 22)), c=COL[c], alpha=(.3 if c == 4 else (.7 if big else .85)), edgecolor="none", zorder=(1 if c == 4 else 3), rasterized=True)
        A_.set_xticks([]); A_.set_yticks([]); A_.set_title(f"{nm} · {dn} · {len(np.unique(y))} classes", fontsize=17, loc="left", pad=24)
        A_.text(0, 1.012, "n = " + ", ".join(f"{(y == c).sum()} {CL[c]}" for c in range(5) if (y == c).any()) + extra, transform=A_.transAxes, fontsize=11, va="bottom")
        A_.text(0.985, 0.02, sil_txt(z, y), transform=A_.transAxes, fontsize=14, va="bottom", ha="right", fontweight="bold", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#bbbbbb", alpha=.9), zorder=10)
f.legend(handles=[Line2D([], [], marker="o", ls="", color=COL[c], label=CL[c], markersize=7) for c in range(5)], loc="lower center", ncol=5, frameon=False, fontsize=16, markerscale=1.6, handletextpad=0.3, columnspacing=1.6)
f.tight_layout(rect=(0, 0.06, 1, 1)); o = R / f"latent_figures/hybrid_2x2_{_M}_survey372.png"; f.savefig(o, dpi=110); print(o)
