"""Person->robot (human->robot) latent figures in STARS's style (t-SNE perplexity min(30,max(5,n/3)), seed 42, 1000 iters; PCA 2): the 399 survey people, retrained encoders (hybrid HST, STARS), encoder seed 0, raw latent (256-d), coloured by the plurality person-action label
(64 avoid, 0 follow, 2 overtake, 2 yield, 331 not consider; so avoid-vs-follow does not exist for this direction). Output reports/p2r_latent/*.png. Usage: python stage2/latent/p2r_latent_fig.py (venv scand-hst)"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import sys; from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(_SELF.parents[1])); from common import OUT
from sklearn.manifold import TSNE; from sklearn.decomposition import PCA; from sklearn.metrics import silhouette_score
O = _SELF.parents[2] / "reports/p2r_latent"; O.mkdir(exist_ok=True, parents=True)
CL = ["avoid", "follow", "overtake", "yield to", "not consider"]; COL = ["#d55e00", "#0072b2", "#009e73", "#cc79a7", "#999999"]
meta = pd.read_csv(OUT / "sns_native_all_filled/people.csv"); y = meta.person_action_label.values.astype(int)
for tag, nm in (("hybrid_release_m_s0", "Hybrid HST encoder (retrained)"), ("stars_release_m_s0", "STARS encoder (retrained)")):
    H = np.load(OUT / tag / "human_latents_sns_native_all_filled.npy"); H = H.reshape(len(H), -1)
    for sel, k in ((np.ones(len(y), bool), "5class"), (np.isin(y, [0, 4]), "avoid_vs_not_consider")):
        z, yy = H[sel], y[sel]; f, ax = plt.subplots(1, 2, figsize=(13, 5.5)); sil = silhouette_score(z, yy)
        for j, mth in enumerate(("tsne", "pca")):
            e = TSNE(2, random_state=42, perplexity=min(30., max(5., len(z) / 3.)), max_iter=1000).fit_transform(z) if mth == "tsne" else PCA(2, random_state=42).fit_transform(z)
            for c in (4, 3, 2, 0):
                if (yy == c).any(): ax[j].scatter(*e[yy == c].T, s=18 if c else 30, c=COL[c], alpha=.6 if c else .9, edgecolor="none" if c else "k", lw=.4, label=f"{CL[c]} (n={(yy==c).sum()})")
            ax[j].set_title(mth.upper()); ax[j].legend(fontsize=8); ax[j].set_xticks([]); ax[j].set_yticks([])
        f.suptitle(f"{nm}: person->robot, 399 survey people, {k.replace('_',' ')}  (silhouette {sil:.2f})"); f.tight_layout(); fn = O / f"{tag.split('_')[0]}_{k}.png"; f.savefig(fn, dpi=100); plt.close(f); print(fn.name, round(sil, 3), len(yy))
