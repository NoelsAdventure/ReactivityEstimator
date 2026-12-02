"""Robot->person latent figures for the HYBRID HST encoder (retrained, seed 0), in STARS's figure style (t-SNE perplexity min(30,max(5,n/3)), seed 42, 1000 iters; PCA 2): (a) validation ('dev') split of the stage-2 STARS episodes (STARS's 5-class robot->person labels), (b) the 399 survey people (q_robot_action).
Output reports/hybrid_r2p_latent/*.png. Usage: python stage2/latent/hybrid_r2p_latent_fig.py (venv scand-hst)"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import sys; from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(_SELF.parents[1])); from common import OUT, load_store, split_indices, target_nodes
from sklearn.manifold import TSNE; from sklearn.decomposition import PCA; from sklearn.metrics import silhouette_score
O = _SELF.parents[2] / "reports/hybrid_r2p_latent"; O.mkdir(exist_ok=True, parents=True)
CL = ["avoid", "follow", "overtake", "yield", "not_consider"]; COL = ["#d55e00", "#0072b2", "#009e73", "#cc79a7", "#999999"]; run = "hybrid_release_m_s0"
lat = np.load(OUT / run / "latents.npz"); st = load_store(); sp = split_indices(st); yd = np.asarray(target_nodes(st, sp["dev"])[2]).astype(int); print("dev latents", lat["dev"].shape, "labels", np.bincount(yd, minlength=5).tolist())
meta = pd.read_csv(OUT / "sns_native_all_filled/people.csv"); hl = np.load(OUT / run / "human_latents_sns_native_all_filled.npy").reshape(len(meta), -1); ys = meta.label.values; ok = np.isin(ys, np.arange(5)); print("survey labelled", ok.sum(), np.bincount(ys[ok].astype(int), minlength=5).tolist())
def fig(z, y, name, title):
    for sel, tag in ((np.ones(len(y), bool), "5class"), (np.isin(y, [0, 1]), "avoid_vs_follow")):
        zz, yy = z[sel], y[sel]; f, ax = plt.subplots(1, 2, figsize=(13, 5.5)); sil = silhouette_score(zz, yy)
        for j, mth in enumerate(("tsne", "pca")):
            e = TSNE(2, random_state=42, perplexity=min(30., max(5., len(zz) / 3.)), max_iter=1000).fit_transform(zz) if mth == "tsne" else PCA(2, random_state=42).fit_transform(zz)
            for c in (4, 3, 2, 1, 0):
                if (yy == c).any(): ax[j].scatter(*e[yy == c].T, s=18, c=COL[c], alpha=.6, label=f"{CL[c]} (n={(yy==c).sum()})")
            ax[j].set_title(mth.upper()); ax[j].legend(fontsize=8); ax[j].set_xticks([]); ax[j].set_yticks([])
        f.suptitle(f"{title}: {tag.replace('_',' ')}  (silhouette in latent: {sil:.2f})"); f.tight_layout(); f.savefig(O / f"{name}_{tag}.png", dpi=100); plt.close(f); print(name, tag, len(yy), round(sil, 3), flush=True)
fig(lat["dev"], yd, "val", "Hybrid HST encoder, validation split (robot->person labels)")
fig(hl[ok], ys[ok].astype(int), "survey", "Hybrid HST encoder, survey people (robot->person labels)")
