"""Same figure as latent_full_mt_dir.py, but STARS and Hybrid are the retrained models whose input has the 4 s HST forecast appended (stars_fc_s0, hybrid_fc_s0, store v1_stage2_fc); MT unchanged. Rows = direction. Robot-person latent figure on the FULL STARS train+dev nodes (12,351 people): rows PCA / t-SNE, columns retrained STARS, hybrid, Multi-Transmotion. Colour = STARS heuristic labels (5 classes), same as the earlier 'Heuristic' top row.
MT latent = fine-tuned trajectory-only MT (models/mt_ft/traj_only_s0, target token at the last observed frame; the MT session's own model and latent hook), fed DIRECTLY from the STARS store instead of ViTDet tracks:
window = last 2 s of the episode (10 frames at 0.2 s, linear interpolation of the ~3.9 Hz rows; all 12,351 nodes have 20 valid rows), neighbours = other people of the episode within 10 m at the last frame (5 nearest), no pose, no robot (MT has no robot input).
Usage: CUDA_VISIBLE_DEVICES=3 SNS_DIR=sns_native_all_filled PYTHONPATH=src:stage2 python stage2/latent_full_mt.py (venv scand-hst). Output reports/latent_figures/r2p_p2r_3x2_<method>.png (env METHOD=pca|tsne); top row robot-person (STARS labels, 5 classes), bottom row person-robot (rule-v2 avoid vs not)"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import os, sys
from pathlib import Path
os.environ.setdefault("SNS_DIR", "sns_native_all_filled")
import numpy as np, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
sys.path.insert(0, str(_SELF.parents[1]))
from common import OUT, load_store, split_indices, target_nodes
import all399_eval as A
from scand_hst.mt.build_windows import N_NB, NB_RADIUS, OBS_F
from scand_hst.mt.build_windows_vit import UID
from scand_hst.mt.finetune import CKPT_ROOT, make_model
from scand_hst.mt.latent_ft import run_traj_only
R = _SELF.parents[2] / "reports/latent_figures"; GRID = np.arange(OBS_F) * 0.2
st = load_store(); sp = split_indices(st); er, sl = [], []
for k in ("train", "dev"):
    r, p, _ = target_nodes(st, sp[k]); er += list(r); sl += list(p)
er, sl = np.array(er), np.array(sl); n = len(er)
CACHE = OUT / "mt_full_traj_latents.npy"
if CACHE.exists(): lat_mt = np.load(CACHE)
else:
    tgt = np.full((n, 30, 2), np.nan, np.float32); nb = np.full((n, N_NB, OBS_F, 2), np.nan, np.float32); kk = np.zeros(n, int); nnb = []
    for i, (r, p) in enumerate(zip(er, sl)):
        t = st["t_s"][r]; tg = t[-1] - GRID[-1] + GRID; xy = st["pos"][r, :, :, :2]; v = st["pos_valid"][r]
        f = lambda q: np.stack([np.interp(tg, t[v[q]], xy[q, v[q], c]) for c in range(2)], 1).astype(np.float32)
        tgt[i, :OBS_F] = f(p); cand = []
        for q in np.where(st["person_valid"][r])[0]:
            if q == p or v[q].sum() < 5: continue
            if t[v[q]][0] > tg[-1] or t[v[q]][-1] < tg[0]: continue
            g = f(q); d = float(np.linalg.norm(g[-1] - tgt[i, OBS_F - 1]))
            if d <= NB_RADIUS: cand.append((d, g))
        cand.sort(key=lambda x: x[0])
        for j, (_, g) in enumerate(cand[:N_NB]): nb[i, j] = g
        kk[i] = min(len(cand), N_NB)
    print("nodes", n, "neighbour counts", np.bincount(kk, minlength=6), flush=True)
    d = dict(target=tgt, nb_obs=nb, k=kk, pose_t=np.full((n, OBS_F, len(UID), 3), np.nan, np.float32), pose_nb=np.full((n, N_NB, OBS_F, len(UID), 3), np.nan, np.float32))
    m = make_model("traj_only", "cuda:0"); m.load_state_dict(torch.load(CKPT_ROOT / "traj_only_s0" / "best.pt", map_location="cpu", weights_only=False)["model"]); m.eval()
    lat_mt = run_traj_only(m, d); np.save(CACHE, lat_mt)
FC = OUT.parent.parent / "v1_stage2_fc/stage2a"
lat = {"stars_release_m_s0": np.vstack([np.load(FC / "stars_fc_s0" / "latents.npz")[s] for s in ("train", "dev")]), "hybrid_release_m_s0": np.vstack([np.load(FC / "hybrid_fc_s0" / "latents.npz")[s] for s in ("train", "dev")])}
y = np.concatenate([A.Y["robot"]["train"], A.Y["robot"]["dev"]]).astype(int); assert len(y) == n == len(lat_mt) == len(lat["stars_release_m_s0"]); print("class counts", np.bincount(y, minlength=5), "MT latent norm median", np.median(np.linalg.norm(lat_mt, axis=1)).round(2))
CL = ["avoid", "follow", "overtake", "yield", "not consider"]; COL = ["#d55e00", "#0072b2", "#009e73", "#cc79a7", "#9a9a9a"]; panels = [("STARS + HST forecast", lat["stars_release_m_s0"]), ("Hybrid + HST forecast", lat["hybrid_release_m_s0"]), ("MT", lat_mt)]
METHOD = os.environ.get("METHOD", "pca")
def red(z): return TSNE(2, random_state=42, perplexity=30., max_iter=1000).fit_transform(z) if METHOD == "tsne" else PCA(2, random_state=42).fit_transform(z)
ya = np.where(np.concatenate([A.Y["person"]["train"], A.Y["person"]["dev"]]) == 1, 0, 4)   # person-robot: rule-v2 avoid (0) vs not (4)
rows = [("robot-person", y), ("person-robot", ya)]; E = {nm: red(z) for nm, z in panels}
f, ax = plt.subplots(2, 3, figsize=(20, 14))
for r_, (dn, yy) in enumerate(rows):
    for a, (nm, z) in zip(ax[r_], panels):
        e = E[nm]
        for c in (4, 3, 2, 1, 0):
            if (yy == c).any(): a.scatter(*e[yy == c].T, c=COL[c], edgecolor="none", s=3 if c == 4 else (6 if c < 2 else 28), alpha=.7 if c == 4 else 1)
        a.set_xticks([]); a.set_yticks([]); a.set_title(f"{nm} · Heuristic · {dn} · {len(np.unique(yy))} classes", fontsize=12.5, pad=24)
        a.text(0, 1.012, "n = " + ", ".join(f"{(yy == c).sum()} {('not avoid' if dn == 'person-robot' and c == 4 else CL[c])}" for c in range(5) if (yy == c).any()), transform=a.transAxes, fontsize=10.5, va="bottom")
        a.text(0.985, 0.02, f"silhouette {silhouette_score(z, yy):.2f}", transform=a.transAxes, fontsize=14, va="bottom", ha="right", fontweight="bold", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#bbbbbb", alpha=.9), zorder=10)
h = [Line2D([], [], marker="o", ls="", color=COL[c], label=CL[c], markersize=7) for c in range(5)]
f.legend(handles=h, loc="lower center", ncol=5, frameon=False, fontsize=14, markerscale=1.5, handletextpad=0.3, columnspacing=1.2); f.tight_layout(rect=(0, 0.04, 1, 1)); o = R / f"r2p_p2r_3x2_forecast_{METHOD}.png"; f.savefig(o, dpi=120); print(o, "p2r counts", np.bincount(ya, minlength=5))
