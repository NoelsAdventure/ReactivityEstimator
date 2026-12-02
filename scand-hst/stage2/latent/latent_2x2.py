"""2x2 latent figure, retrained STARS encoder (seed 0), t-SNE (STARS recipe: perplexity min(30,max(5,n/3)), seed 42, 1000 iters). Top row = validation ('dev') split, 2,011 nodes; bottom row = the 399 survey people. Each row shares ONE t-SNE layout; left colours = robot->person labels (5 classes), right = person->robot labels
(validation: rule-v2 avoid / not avoid, the only person->robot label there; survey: human q_person_action, 5 classes). Output reports/latent_figures/stars_2x2_tsne.png. Usage: python stage2/latent/latent_2x2.py (venv scand-hst)"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import sys; from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
sys.path.insert(0, str(_SELF.parents[1])); os_env = __import__("os").environ; os_env["SNS_DIR"] = "sns_native_all_filled"
from common import OUT
import all399_eval as A
from sklearn.manifold import TSNE; from sklearn.metrics import silhouette_score
CL = ["avoid", "follow", "overtake", "yield", "not consider"]; COL = ["#d55e00", "#0072b2", "#009e73", "#cc79a7", "#9a9a9a"]; run = "stars_release_m_s0"
lat = np.load(OUT / run / "latents.npz"); zv = lat["dev"]; yr_v = np.asarray(A.Y["robot"]["dev"]).astype(int); yp_v = np.asarray(A.Y["person"]["dev"]).astype(int)   # rule-v2: 1 = avoid
meta = pd.read_csv(OUT / "sns_native_all_filled/people.csv"); zs = np.load(OUT / run / "human_latents_sns_native_all_filled.npy").reshape(len(meta), -1); yr_s = meta.label.values.astype(int); yp_s = meta.person_action_label.values.astype(int)
from sklearn.decomposition import PCA; PCA_ = os_env.get("METHOD") == "pca"
tsne = lambda z: PCA(2, random_state=42).fit_transform(z) if PCA_ else TSNE(2, random_state=42, perplexity=min(30., max(5., len(z) / 3.)), max_iter=1000).fit_transform(z)
yp_v5 = np.where(yp_v == 1, 0, 4)   # rule-v2 avoid -> class 0 colour, else not consider colour
rows = [("Heuristic", zv, tsne(zv), yr_v, yp_v5, ""), ("Survey 399", zs, tsne(zs), yr_s, yp_s, "")]
f, ax = plt.subplots(2, 2, figsize=(12, 11.5))
for i, (nm, z, e, yr, yp, pn) in enumerate(rows):
    for j, (y, dn, sub) in enumerate(((yr, "robot-person", "STARS labels" if i == 0 else "human labels"), (yp, "person-robot", pn))):
        A_ = ax[i, j]; sil = silhouette_score(z, y)
        for c in (4, 3, 2, 1, 0):
            if (y == c).any(): A_.scatter(*e[y == c].T, s=(10 if c == 4 else 22), c=COL[c], alpha=(.35 if c == 4 else .85), edgecolor="none", zorder=(1 if c == 4 else 3), rasterized=True)
        A_.set_xticks([]); A_.set_yticks([]); A_.set_title(f"{nm} · {dn} · {len(np.unique(y))} classes", fontsize=17, loc="left", pad=24); A_.text(0, 1.012, "n = " + ", ".join(f"{(y == c).sum()} {CL[c]}" for c in range(5) if (y == c).any()), transform=A_.transAxes, fontsize=12.5, va="bottom"); A_.text(0.985, 0.02, f"silhouette {sil:.2f}", transform=A_.transAxes, fontsize=14, va="bottom", ha="right", fontweight="bold", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#bbbbbb", alpha=.9), zorder=10)
f.legend(handles=[Line2D([], [], marker="o", ls="", color=COL[c], label=CL[c], markersize=7) for c in range(5)], loc="lower center", ncol=5, frameon=False, fontsize=16, markerscale=1.6, handletextpad=0.3, columnspacing=1.6)
f.tight_layout(rect=(0, 0.06, 1, 1)); o = _SELF.parents[2] / "reports/latent_figures" / ("stars_2x2_pca.png" if PCA_ else "stars_2x2_tsne.png"); f.savefig(o, dpi=110); print(o)
