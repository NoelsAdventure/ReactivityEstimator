"""[PERSON->ROBOT VERSION: identical embeddings to latent_3x1_mt.py (r2p_3x1_<method>.png), only the colour = heuristic person->robot rule-v3 + veto label.]
Robot-person latent figure, three panels on the SAME people: retrained STARS, hybrid, Multi-Transmotion (fine-tuned trajectory-only, last-observed target token). Colour = STARS heuristic labels (5 classes).
People = the MT session's behaviour_windows people (STARS verified/probable matches mapped to a ViTDet track) that are present in the stage-2 train+dev nodes (3,672) = the same mask as scand_hst/mt/classify_table.py.
Env METHOD=pca|tsne (tsne = STARS recipe: perplexity min(30,max(5,n/3)), seed 42, 1000 iters). Output reports/latent_figures/r2p_3x1_<method>.png. Usage: PYTHONPATH=src:stage2 python stage2/latent_3x1_mt.py (venv scand-hst)"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import os, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
sys.path.insert(0, str(_SELF.parents[1]))
from common import OUT, load_store, split_indices, target_nodes
from scand_hst.mt.build_windows_vit import OUT_DEFAULT
M = os.environ.get("METHOD", "pca"); R = _SELF.parents[2] / "reports/latent_figures"
red = lambda z: TSNE(2, random_state=42, perplexity=min(30., max(5., len(z) / 3.)), max_iter=1000).fit_transform(z) if M == "tsne" else PCA(2, random_state=42).fit_transform(z)
meta = pd.read_parquet(OUT_DEFAULT / "behaviour_meta.parquet"); B = np.load(OUT_DEFAULT / "ft_eval" / "behaviour_latents.npz")
st = load_store(); sp = split_indices(st); er, sl = [], []
for k in ("train", "dev"):
    r, p, _ = target_nodes(st, sp[k]); er += list(r); sl += list(p)
key = {(st["episode"][r], int(st["person_id"][r, p])): i for i, (r, p) in enumerate(zip(er, sl))}
mi = np.array([key.get((e, int(p)), -1) for e, p in zip(meta.episode, meta.person)]); ok = mi >= 0
lat = {r: np.vstack([np.load(OUT / r / "latents.npz")[s] for s in ("train", "dev")])[mi[ok]] for r in ("stars_release_m_s0", "hybrid_release_m_s0")}
import os as _os; _os.environ["LABEL"] = "v3veto"; _c = (_SELF.parents[1]).joinpath("compare_encoders_heuristic.py").read_text(); _ns = {}
exec(_c[:_c.index("d = robot_feats(")], _ns); assert (_ns["ok"] == ok).all()
y = np.where(_ns["y"] == 1, 0, 4).astype(int); print("people", int(ok.sum()), "p2r rule-v3 + veto avoid", int((y == 0).sum()))
CL = ["avoid", "follow", "overtake", "yield", "not avoid"]; COL = ["#d55e00", "#0072b2", "#009e73", "#cc79a7", "#9a9a9a"]
panels = [("STARS", lat["stars_release_m_s0"]), ("Ours", lat["hybrid_release_m_s0"]), ("MT", B["lat0"][ok])]
f, ax = plt.subplots(1, 3, figsize=(20, 7.4))
for a, (nm, z) in zip(ax, panels):
    e = red(z)
    for c in (4, 3, 2, 1, 0):
        if (y == c).any(): a.scatter(*e[y == c].T, c=COL[c], edgecolor="none", s=5 if c == 4 else (12 if c < 2 else 40), alpha=.8 if c == 4 else 1, zorder=2 + (4 - c) * 0)
    a.set_xticks([]); a.set_yticks([]); a.set_title(f"{nm} · Heuristic · person-robot · 2 classes", fontsize=17, pad=24)
    a.text(0, 1.012, "n = " + ", ".join(f"{(y == c).sum()} {CL[c]}" for c in (0, 4)), transform=a.transAxes, fontsize=11, va="bottom")
    a.text(0.985, 0.02, f"silhouette {silhouette_score(z, y):.2f}", transform=a.transAxes, fontsize=14, va="bottom", ha="right", fontweight="bold", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#bbbbbb", alpha=.9), zorder=10)
h = [Line2D([], [], marker="o", ls="", color=COL[c], label=CL[c], markersize=7) for c in (0, 4)]
f.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=14, markerscale=1.5, handletextpad=0.3, columnspacing=1.2); f.tight_layout(rect=(0, 0.07, 1, 1))
o = R / f"p2r_v3_3x1_{M}.png"; f.savefig(o, dpi=130); print(o)
