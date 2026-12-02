"""Released STARS encoder on BOTH sets, same pipeline: (a) STARS eval file (372 people), (b) the 399 SNS people rebuilt into STARS graph format by stage2/sns399_h5.py. PCA of the 128-d human-node latents, coloured by robot->person label.
Row 1: PCA fitted on each set alone. Row 2: one PCA fitted on both sets together, same axes. Output reports/latent_figures/stars_372_vs_399_pca.png. Usage: CUDA_VISIBLE_DEVICES=1 python stage2/latent_372_399.py SNS399.h5 (venv scand-hst)"""
import sys; from pathlib import Path
import numpy as np, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
S = Path(__file__).resolve().parents[2] / "stars/src"; sys.path.insert(0, str(S))
from torch_geometric.loader import DataLoader
from dataloaders.unified_graph_dataset_v1 import UnifiedGraphDataset
from models.hgnn_combined_v2 import HGNNCombinedVAE
D = S.parent / "data"; dev = torch.device("cuda"); CL = ["avoid", "follow", "overtake", "yield", "not consider"]; COL = ["#d55e00", "#0072b2", "#009e73", "#cc79a7", "#9a9a9a"]
ck = torch.load(D / "best_model_optuna.pt", map_location="cpu", weights_only=False); a = ck["args"]
exec([l for l in open(Path(__file__).with_name("stars_released_eval.py")).read().splitlines() if l.startswith("m = HGNNCombinedVAE")][0]); m.load_state_dict(ck["model_state_dict"], strict=False); m.eval()
def embed(path):
    ds = UnifiedGraphDataset(str(path), ssub=True, robot_mean=ck["robot_mean"], robot_std=ck["robot_std"]); Z, Y = [], []
    for b in DataLoader(ds, batch_size=1, shuffle=False):
        b = b.to(dev)
        with torch.no_grad(): z = m.encode_nodes(b)
        k = b.action_label != -100; Z.append(z[k].cpu()); Y.append(b.action_label[k].cpu())
    return torch.cat(Z).numpy(), torch.cat(Y).long().numpy()
Z1, Y1 = embed(D / "social_nav_eval_combined.h5"); Z2, Y2 = embed(sys.argv[1]); print("372 file:", len(Y1), np.bincount(Y1, minlength=5).tolist(), "| 399 SNS:", len(Y2), np.bincount(Y2, minlength=5).tolist())
sets = [("STARS file", Z1, Y1), ("SNS", Z2, Y2)]; U = PCA(2, random_state=42).fit(np.vstack([Z1, Z2]))
f, ax = plt.subplots(2, 2, figsize=(12, 11.5))
for r in range(2):
    for j, (nm, Z, Y) in enumerate(sets):
        e = PCA(2, random_state=42).fit_transform(Z) if r == 0 else U.transform(Z); A = ax[r, j]
        for c in (4, 3, 2, 1, 0):
            if (Y == c).any(): A.scatter(*e[Y == c].T, s=(10 if c == 4 else 24), c=COL[c], alpha=(.35 if c == 4 else .85), edgecolor="none", zorder=(1 if c == 4 else 3))
        A.set_xticks([]); A.set_yticks([]); A.set_title(f"{nm} · {len(Y)} people · " + ("own PCA" if r == 0 else "shared PCA"), fontsize=17, loc="left", pad=24); A.text(0, 1.012, "n = " + ", ".join(f"{(Y == c).sum()} {CL[c]}" for c in range(5) if (Y == c).any()), transform=A.transAxes, fontsize=12.5, va="bottom")
f.legend(handles=[Line2D([], [], marker="o", ls="", color=COL[c], label=CL[c], markersize=7) for c in range(5)], loc="lower center", ncol=5, frameon=False, fontsize=16, markerscale=1.6, handletextpad=0.3, columnspacing=1.6)
f.tight_layout(rect=(0, 0.06, 1, 1)); o = Path(__file__).resolve().parents[1] / "reports/latent_figures/stars_372_vs_399_pca.png"; f.savefig(o, dpi=110); print(o)
np.savez(Path(__file__).resolve().parents[1] / "reports/latent_372_399.npz", Z372=Z1, Y372=Y1, Z399=Z2, Y399=Y2)
