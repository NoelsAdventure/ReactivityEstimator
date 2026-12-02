"""One tidy latent-figure set (replaces stars_latent_fig / p2r_latent_fig / hybrid_r2p_latent_fig outputs). STARS's figure recipe: frozen encoder -> per-human-node latent -> t-SNE (perplexity min(30,max(5,n/3)), seed 42, 1000 iters) / PCA 2.
Robot->person (STARS labels): released STARS encoder + hybrid HST encoder (retrained, seed 0), on the validation split and on the survey. Person->robot (survey q_person_action): hybrid and STARS retrained encoders, 399 survey people.
Output reports/latent_figures/{r2p,p2r}_{tsne,pca}.png (+ coords.npz). Usage: CUDA_VISIBLE_DEVICES=1 python stage2/latent/latent_figures.py (venv scand-hst)"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import sys; from pathlib import Path
import numpy as np, pandas as pd, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.manifold import TSNE; from sklearn.decomposition import PCA; from sklearn.metrics import silhouette_score
sys.path.insert(0, str(_SELF.parents[1])); from common import OUT, load_store, split_indices, target_nodes
S = _SELF.parents[3] / "stars/src"; sys.path.insert(0, str(S))
from torch_geometric.loader import DataLoader
from dataloaders.unified_graph_dataset_v1 import UnifiedGraphDataset
from models.hgnn_combined_v2 import HGNNCombinedVAE
D = S.parent / "data"; R = _SELF.parents[2] / "reports"; O = R / "latent_figures"; O.mkdir(exist_ok=True, parents=True)
CL = ["avoid", "follow", "overtake", "yield", "not consider"]; COL = ["#d55e00", "#0072b2", "#009e73", "#cc79a7", "#9a9a9a"]
def tsne(z): return TSNE(2, random_state=42, perplexity=min(30., max(5., len(z) / 3.)), max_iter=1000).fit_transform(z)
def pca(z): return PCA(2, random_state=42).fit_transform(z)
# ---- STARS released encoder latents (robot->person)
ck = torch.load(D / "best_model_optuna.pt", map_location="cpu", weights_only=False); a = ck["args"]; dev = torch.device("cuda")
exec([l for l in open((_SELF.parents[1]).joinpath("stars_released_eval.py")).read().splitlines() if l.startswith("m = HGNNCombinedVAE")][0]); m.load_state_dict(ck["model_state_dict"], strict=False); m.eval()
def embed(path, ssub):
    ds = UnifiedGraphDataset(str(path), ssub=ssub, robot_mean=ck["robot_mean"], robot_std=ck["robot_std"]); Z, Y, G = [], [], []
    for i, b in enumerate(DataLoader(ds, batch_size=1, shuffle=False)):
        b = b.to(dev)
        with torch.no_grad(): z = m.encode_nodes(b)
        k = b.action_label != -100; Z.append(z[k].cpu()); Y.append(b.action_label[k].cpu()); G += [i] * int(k.sum())
    return torch.cat(Z).numpy(), torch.cat(Y).long().numpy(), np.array(G)
Zc, Yc, Gc = embed(D / "combined_v1.h5", False); va = np.isin(Gc, np.array(torch.load(D / "split_indices_final.pt", weights_only=False)["val"])); Ze, Ye, _ = embed(D / "social_nav_eval_combined.h5", True)
# ---- hybrid latents (robot->person) and survey people (both directions)
run = "hybrid_release_m_s0"; lat = np.load(OUT / run / "latents.npz"); st = load_store(); sp = split_indices(st); yd = np.asarray(target_nodes(st, sp["dev"])[2]).astype(int)
meta = pd.read_csv(OUT / "sns_native_all_filled/people.csv"); hl = lambda t: np.load(OUT / t / "human_latents_sns_native_all_filled.npy").reshape(len(meta), -1)
R2P = [("STARS (released) · validation split", Zc[va], Yc[va]), ("STARS (released) · survey", Ze, Ye), ("Hybrid HST · validation split", lat["dev"], yd), ("Hybrid HST · survey", hl(run), meta.label.values.astype(int))]
yp = meta.person_action_label.values.astype(int); P2R = [("Hybrid HST · survey", hl(run), yp), ("STARS (retrained) · survey", hl("stars_release_m_s0"), yp)]
def sheet(rows, minor, mname, fname, title, red):
    cols = ((f"{CL[0]} vs {CL[minor]}", np.array([0, minor])), ("all classes", np.arange(5)))
    f, ax = plt.subplots(len(rows), 2, figsize=(10.5, 4.6 * len(rows)), squeeze=False); coords = {}
    for i, (nm, Z, Y) in enumerate(rows):
        for j, (cn, keep) in enumerate(cols):
            k = np.isin(Y, keep); z, y = Z[k], Y[k]; e = red(z); coords[f"{i}{j}"] = np.c_[e, y]; sil = silhouette_score(z, y) if len(np.unique(y)) > 1 else float("nan"); A = ax[i, j]
            for c in (4, 3, 2, 1, 0):
                if (y == c).any(): A.scatter(*e[y == c].T, s=(10 if c == 4 else 22), c=COL[c], alpha=(.35 if c == 4 else .8), edgecolor="none", zorder=(1 if c == 4 else 3), rasterized=True)
            A.set_xticks([]); A.set_yticks([]); A.set_title(f"{nm} · {cn} · silhouette {sil:.2f}\nn = " + ", ".join(f"{(y == c).sum()} {CL[c]}" for c in (0, 1, 2, 3, 4) if (y == c).any()), fontsize=8, loc="left")
    h = [Line2D([], [], marker="o", ls="", color=COL[c], label=CL[c], markersize=7) for c in range(5)]; f.legend(handles=h, loc="lower center", ncol=5, frameon=False); f.suptitle(title + f"  ({mname})", fontsize=12, x=0.02, ha="left"); f.tight_layout(rect=(0, 0.03, 1, 0.97)); f.savefig(O / fname, dpi=110); plt.close(f); return coords
for mname, red in (("t-SNE", tsne), ("PCA", pca)):
    t = mname.lower().replace("-", ""); sheet(R2P, 1, mname, f"r2p_{t}.png", "Robot → person latent (STARS labels: what the robot does to the person)", red); sheet(P2R, 4, mname, f"p2r_{t}.png", "Person → robot latent (survey q_person_action; no person is plurality 'follow', so avoid vs not consider)", red); print(mname, "done", flush=True)
