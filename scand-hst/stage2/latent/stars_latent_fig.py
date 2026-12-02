"""Recreate STARS's own latent figure (stars/src/visualize_probes_latent.py: frozen encoder -> human-node latents of labelled nodes -> t-SNE (perplexity min(30,max(5,n/3)), seed 42, 1000 iters) and PCA, coloured by the 5 SNS action classes), using the released encoder
datasets/stars_release/best_model_optuna.pt. Data: the human-labelled survey file social_nav_eval_combined.h5 (what STARS's script uses for --split test; the 88 test graphs of combined_v1 hold no labelled humans) and the combined_v1 val split. Also avoid-vs-follow only. Output reports/stars_latent/*.png. Usage: CUDA_VISIBLE_DEVICES=1 python stage2/latent/stars_latent_fig.py (venv scand-hst)"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import sys; from pathlib import Path
import numpy as np, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.manifold import TSNE; from sklearn.decomposition import PCA; from sklearn.metrics import silhouette_score
S = _SELF.parents[3] / "stars/src"; sys.path.insert(0, str(S))
from torch_geometric.loader import DataLoader
from dataloaders.unified_graph_dataset_v1 import UnifiedGraphDataset
from models.hgnn_combined_v2 import HGNNCombinedVAE
D = S.parent / "data"; OUT = _SELF.parents[2] / "reports/stars_latent"; OUT.mkdir(exist_ok=True, parents=True); dev = torch.device("cuda")
CL = ["avoid", "follow", "overtake", "yield", "not_consider"]; COL = ["#d55e00", "#0072b2", "#009e73", "#cc79a7", "#999999"]
ck = torch.load(D / "best_model_optuna.pt", map_location="cpu", weights_only=False); a = ck["args"]
src = open((_SELF.parents[1]).joinpath("stars_released_eval.py")).read(); line = [l for l in src.splitlines() if l.startswith("m = HGNNCombinedVAE")][0]; exec(line); m.load_state_dict(ck["model_state_dict"], strict=False); m.eval()
def embed(path, ssub):
    ds = UnifiedGraphDataset(str(path), ssub=ssub, robot_mean=ck["robot_mean"], robot_std=ck["robot_std"]); Z, Y, G = [], [], []
    for i, b in enumerate(DataLoader(ds, batch_size=1, shuffle=False)):
        b = b.to(dev)
        with torch.no_grad(): z = m.encode_nodes(b)
        k = b.action_label != -100; Z.append(z[k].cpu()); Y.append(b.action_label[k].cpu()); G += [i] * int(k.sum())
    return torch.cat(Z).numpy(), torch.cat(Y).long().numpy(), np.array(G)
def red(z, method):
    return TSNE(2, random_state=42, perplexity=min(30.0, max(5.0, len(z) / 3.0)), max_iter=1000).fit_transform(z) if method == "tsne" else PCA(2, random_state=42).fit_transform(z)
def fig(z, y, name, title):
    for sel, tag in ((np.ones(len(y), bool), "5class"), (np.isin(y, [0, 1]), "avoid_vs_follow")):
        zz, yy = z[sel], y[sel]; f, ax = plt.subplots(1, 2, figsize=(13, 5.5)); info = {}
        for j, mth in enumerate(("tsne", "pca")):
            e = red(zz, mth)
            for c in np.unique(yy): ax[j].scatter(*e[yy == c].T, s=18, c=COL[c], alpha=.6, label=f"{CL[c]} (n={(yy==c).sum()})")
            ax[j].set_title(f"{mth.upper()}"); ax[j].legend(fontsize=8); ax[j].set_xticks([]); ax[j].set_yticks([])
        sil = silhouette_score(zz, yy) if len(np.unique(yy)) > 1 else float("nan"); f.suptitle(f"{title}: {tag.replace('_',' ')}  (silhouette in 128-d: {sil:.2f})"); f.tight_layout(); f.savefig(OUT / f"{name}_{tag}.png", dpi=100); plt.close(f); print(name, tag, len(yy), "silhouette %.3f" % sil, np.bincount(yy, minlength=5).tolist(), flush=True)
Z, Y, G = embed(D / "combined_v1.h5", False); sp = torch.load(D / "split_indices_final.pt", weights_only=False); te = np.isin(G, np.array(sp["val"])); fig(Z[te], Y[te], "combined_val", "Released STARS encoder, combined_v1 val split (robot->person labels)")
Ze, Ye, _ = embed(D / "social_nav_eval_combined.h5", True); fig(Ze, Ye, "survey", "Released STARS encoder, survey people (robot->person labels)")
