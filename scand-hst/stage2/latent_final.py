"""2x2 PCA. Top row 'Heuristic' = retrained STARS encoder (seed 0) on the FULL train+dev (validation) nodes of the stage-2 STARS data (12,351 nodes): left robot-person (STARS labels, 5 classes), right person-robot (rule-v2 avoid / not avoid).
Bottom row 'Survey 372' = RELEASED STARS encoder on the STARS eval file (372 people): left robot-person labels from that file; right person-robot = the SNS person-action label of the same person, carried over by the position match (stage2/label_compare2.py, position error < 0.5 m); people without a match are drawn pale.
Output reports/latent_figures/stars_2x2_pca_survey372.png. Usage: CUDA_VISIBLE_DEVICES=1 python stage2/latent_final.py (venv scand-hst)"""
import os, sys; from pathlib import Path
os.environ["SNS_DIR"] = "sns_native_all_filled"; sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, pandas as pd, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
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
S = Path(__file__).resolve().parents[2] / "stars/src"; sys.path.insert(0, str(S)); R = Path(__file__).resolve().parents[1] / "reports"
from torch_geometric.loader import DataLoader
from dataloaders.unified_graph_dataset_v1 import UnifiedGraphDataset
from models.hgnn_combined_v2 import HGNNCombinedVAE
D = S.parent / "data"; dev = torch.device("cuda"); CL = ["avoid", "follow", "overtake", "yield", "not consider"]; COL = ["#d55e00", "#0072b2", "#009e73", "#cc79a7", "#9a9a9a", "#b8bec9"]
# ---- top row: retrained STARS, full train+dev
lat = np.load(OUT / "stars_release_m_s0" / "latents.npz"); zt = np.vstack([lat["train"], lat["dev"]])
yr_t = np.concatenate([A.Y["robot"]["train"], A.Y["robot"]["dev"]]).astype(int); yp_t = np.where(np.concatenate([A.Y["person"]["train"], A.Y["person"]["dev"]]) == 1, 0, 4)
# ---- bottom row: released STARS encoder on the 372 file
ck = torch.load(D / "best_model_optuna.pt", map_location="cpu", weights_only=False); a = ck["args"]
exec([l for l in open(Path(__file__).with_name("stars_released_eval.py")).read().splitlines() if l.startswith("m = HGNNCombinedVAE")][0]); m.load_state_dict(ck["model_state_dict"], strict=False); m.eval()
ds = UnifiedGraphDataset(str(D / "social_nav_eval_combined.h5"), ssub=True, robot_mean=ck["robot_mean"], robot_std=ck["robot_std"]); Z, Y, K, NI = [], [], [], []
for i, b in enumerate(DataLoader(ds, batch_size=1, shuffle=False)):
    b = b.to(dev)
    with torch.no_grad(): z = m.encode_nodes(b)
    k = (b.action_label != -100).cpu().numpy(); Z.append(z.cpu().numpy()[k]); Y.append(b.action_label.cpu().numpy()[k]); K += [ds._keys[i]] * int(k.sum()); NI += list(np.where(k)[0])
Z, Y = np.vstack(Z), np.concatenate(Y).astype(int)
meta = pd.read_csv(OUT / "sns_native_all_filled/people.csv"); pm = pd.read_csv(R / "label_compare2_people.csv"); pm["k"] = pm.groupby("sample").cumcount()   # node order inside a sample = order of the h5 human nodes
lut = {(r.clip, int(r.person)): int(l) for r, l in zip(meta.itertuples(), meta.person_action_label)}; pl = {(r.sample, r.k): (lut[(r.clip, int(r.person))] if r.err < 0.5 else 5) for r in pm.itertuples()}
hn = {}; yp = []
for key, ni in zip(K, NI): hn[key] = hn.get(key, -1) + 1; yp.append(pl[(key, hn[key])])
yp = np.array(yp); print("372 nodes", len(Y), "| person-robot labels carried:", int((yp != 5).sum()), "no match:", int((yp == 5).sum()))
rows = [("Heuristic", zt, yr_t, yp_t), ("Survey 372", Z, Y, yp)]
f, ax = plt.subplots(2, 2, figsize=(13, 11.5))
for i, (nm, z, yr, ypp) in enumerate(rows):
    e = red(z)
    for j, (y, dn) in enumerate(((yr, "robot-person"), (ypp, "person-robot"))):
        A_ = ax[i, j]
        for c in (5, 4, 3, 2, 1, 0):
            if (y == c).any(): A_.scatter(*e[y == c].T, **(dict(facecolors="none", edgecolors="#7d8696", linewidths=.7) if c == 5 else dict(c=COL[c], edgecolor="none")), s=((4 if len(y) > 3000 else 10) if c >= 4 else (7 if len(y) > 3000 else 22)), alpha=((.9 if c == 5 else .3) if c >= 4 else (.7 if len(y) > 3000 else .85)), zorder=(1 if c >= 4 else 3), rasterized=True)
        ncl = len([c for c in np.unique(y) if c != 5]); A_.set_xticks([]); A_.set_yticks([]); A_.set_title(f"{nm} · {dn} · {ncl} classes" + (f" · only {int((y != 5).sum())} labelled" if (y == 5).any() else ""), fontsize=17 if not (y == 5).any() else 15, loc="left", pad=24)
        A_.text(0, 1.012, "n = " + ", ".join(f"{(y == c).sum()} {CL[c] if c < 5 else 'no match'}" for c in range(6) if (y == c).any()), transform=A_.transAxes, fontsize=11, va="bottom")
        A_.text(0.985, 0.02, sil_txt(z, y), transform=A_.transAxes, fontsize=14, va="bottom", ha="right", fontweight="bold", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#bbbbbb", alpha=.9), zorder=10)
h = [Line2D([], [], marker="o", ls="", color=COL[c], label=CL[c], markersize=7) for c in range(5)] + [Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor="#7d8696", label="no SNS match", markersize=7)]
f.legend(handles=h, loc="lower center", ncol=6, frameon=False, fontsize=14, markerscale=1.5, handletextpad=0.3, columnspacing=1.2); f.tight_layout(rect=(0, 0.06, 1, 1)); o = R / f"latent_figures/stars_2x2_{_M}_survey372.png"; f.savefig(o, dpi=110); print(o)
