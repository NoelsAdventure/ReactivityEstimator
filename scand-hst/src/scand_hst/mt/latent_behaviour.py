"""Behaviour-labelled latent figures (PCA and t-SNE) from the FINE-TUNED Multi-Transmotion models, same layout/labels/colours as
reports/latent_figures/stars_2x2_*.png (stage2/latent_final.py): columns robot-person (released STARS 5 classes) and person-robot (rule-v2 avoid / not avoid),
here ROWS = MT trajectory-only vs MT trajectory + HMR2 pose (local), instead of Heuristic / Survey-372 rows.
People = STARS verified/probable matches that map to a ViTDet-H track (behaviour_windows.py). Latent = target token after the social transformer at the last
observed frame of the last 2 s (observed inputs only). PCA(2, seed 42); t-SNE recipe of the STARS figures (perplexity min(30, max(5, n/3)), seed 42, 1000 iters).
Run: CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python -m scand_hst.mt.latent_behaviour
"""
import sys
from pathlib import Path

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

from scand_hst.mt.build_windows_vit import OUT_DEFAULT
from scand_hst.mt.eval_pose import joint_mask_for
from scand_hst.mt.finetune import CKPT_ROOT, JOINTS, make_model
from scand_hst.mt.latent_ft import run, run_traj_only

ROOT = CKPT_ROOT.parents[1]
sys.path.insert(0, str(ROOT / "stage2"))
CL = ["avoid", "follow", "overtake", "yield", "not consider"]; COL = ["#d55e00", "#0072b2", "#009e73", "#cc79a7", "#9a9a9a"]
dev = "cuda:0"


def labels(meta):
    from common import load_store
    from p2r_data import rule_v2
    st = load_store(); rule = rule_v2(st["robot"][:, None, :10, :2], st["pos"][:, :, :10, :2]) & st["person_valid"]
    eidx = {e: i for i, e in enumerate(st["episode"])}
    yr, yp = [], []
    for r in meta.itertuples():
        i = eidx[r.episode]; slot = np.where(st["person_valid"][i] & (st["person_id"][i] == int(r.person)))[0]
        yr.append(["avoid", "follow", "overtake", "yield", "not_consider"].index(r.label)); yp.append(0 if (len(slot) and rule[i, slot[0]]) else 4)
    return np.array(yr), np.array(yp)


def main():
    z = np.load(OUT_DEFAULT / "behaviour_windows.npz"); meta = pd.read_parquet(OUT_DEFAULT / "behaviour_meta.parquet")
    d = {k: z[k] for k in ("rec", "track", "target", "nb_obs", "pose_t", "pose_nb")}
    d["k"] = (~np.isnan(d["nb_obs"][:, :, 0, 0])).sum(1)
    yr, yp = labels(meta)
    ck = torch.load(CKPT_ROOT / "traj_only_s0" / "best.pt", map_location="cpu", weights_only=False)
    ft = make_model("traj_only", dev); ft.load_state_dict(ck["model"]); ft.eval()
    L = {"MT trajectory only (fine-tuned)": run_traj_only(ft, d)}
    pre = make_model("pose_local", dev); pre.load_state_dict(torch.load(CKPT_ROOT / "pose_local_s0" / "best.pt", map_location="cpu", weights_only=False)["model"]); pre.eval()
    L["MT trajectory + HMR2 pose (fine-tuned)"] = run(pre, d, "pose_local", joint_mask_for("pose_local", JOINTS))
    np.savez_compressed(OUT_DEFAULT / "ft_eval" / "behaviour_latents.npz", yr=yr, yp=yp, **{f"lat{i}": v for i, v in enumerate(L.values())})
    for name, red in (("pca", lambda x: PCA(2, random_state=42).fit_transform(x)),
                      ("tsne", lambda x: TSNE(2, random_state=42, perplexity=min(30., max(5., len(x) / 3.)), max_iter=1000).fit_transform(x))):
        f, ax = plt.subplots(2, 2, figsize=(13, 11.5)); sil = {}
        for i, (nm, x) in enumerate(L.items()):
            e = red(x)
            for j, (y, dn) in enumerate(((yr, "robot-person"), (yp, "person-robot"))):
                A_ = ax[i, j]
                for c in (4, 3, 2, 1, 0):
                    if (y == c).any():
                        A_.scatter(*e[y == c].T, c=COL[c], edgecolor="none", s=(5 if c == 4 else 14), alpha=(.3 if c == 4 else .8), zorder=(1 if c == 4 else 3), rasterized=True)
                s_ = silhouette_score(x, y); sil[(nm, dn)] = s_
                A_.set_xticks([]); A_.set_yticks([]); A_.set_title(f"{nm} · {dn} · {len(np.unique(y))} classes", fontsize=13, loc="left", pad=24)
                A_.text(0, 1.012, "n = " + ", ".join(f"{(y == c).sum()} {CL[c]}" for c in range(5) if (y == c).any()), transform=A_.transAxes, fontsize=10, va="bottom")
                A_.text(0.985, 0.02, f"silhouette {s_:.2f}", transform=A_.transAxes, fontsize=14, va="bottom", ha="right", fontweight="bold", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#bbbbbb", alpha=.9), zorder=10)
        h = [Line2D([], [], marker="o", ls="", color=COL[c], label=CL[c], markersize=7) for c in range(5)]
        f.legend(handles=h, loc="lower center", ncol=5, frameon=False, fontsize=14, markerscale=1.5)
        f.tight_layout(rect=(0, 0.06, 1, 1)); o = ROOT / "reports" / "latent_figures" / f"mt_ft_{name}_r2p_p2r.png"; f.savefig(o, dpi=110); plt.close(f); print(o, {f"{k[0][:14]}/{k[1]}": round(v, 3) for k, v in sil.items()})


if __name__ == "__main__":
    main()
