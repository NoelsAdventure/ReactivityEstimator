import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import os, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(_SELF.parents[1])); from common import OUT
from sklearn.decomposition import PCA; from sklearn.manifold import TSNE; from sklearn.metrics import silhouette_score
meta = pd.read_csv(OUT / "sns_native_all_filled/people.csv"); y = (meta.person_action_label.values == 0).astype(int); pa0 = meta.pa0.values
c = np.load(_SELF.parents[2] / "reports/p2r_clear_cache.npz")
fig, ax = plt.subplots(2, 2, figsize=(11, 10)); res = {}
for j, (tag, nm, P) in enumerate((("hybrid_release_m_s0", "Hybrid HST encoder", c["P3h"]), ("stars_release_m_s0", "STARS encoder", c["P3s"]))):
    H = np.load(OUT / tag / "human_latents_sns_native_all_filled.npy"); H = H.reshape(len(H), -1); Z = PCA(30, random_state=0).fit_transform((H - H.mean(0)) / (H.std(0) + 1e-6)); E = TSNE(2, perplexity=30, random_state=0, init="pca").fit_transform(Z)
    sil = silhouette_score(Z, y); res[nm] = sil; a = ax[0, j]
    a.scatter(*E[y == 0].T, s=14, c="#0072b2", alpha=.55, label=f"not avoid (n={int((y==0).sum())})"); a.scatter(*E[y == 1].T, s=26, c="#d55e00", edgecolor="k", lw=.4, label=f"avoid (n={int(y.sum())})")
    a.set_title(f"{nm}: human label (silhouette {sil:.2f})"); a.legend(); a.set_xticks([]); a.set_yticks([])
    b = ax[1, j]; sc = b.scatter(*E.T, s=16, c=P, cmap="viridis", vmin=0, vmax=0.5); b.scatter(*E[y == 1].T, s=60, facecolor="none", edgecolor="#d55e00", lw=1); b.set_title(f"{nm}: probe P(avoid) (circled = labelled avoid)"); b.set_xticks([]); b.set_yticks([]); plt.colorbar(sc, ax=b, shrink=.8)
fig.suptitle("Person->robot latent of the 399 survey people (PCA 30 -> t-SNE; one encoder seed)", y=.995); fig.tight_layout()
o = _SELF.parents[2] / "reports/latent_avoid.png"; fig.savefig(o, dpi=110); print(o, res)
