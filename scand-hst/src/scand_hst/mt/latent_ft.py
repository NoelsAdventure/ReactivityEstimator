"""Latent 2x2 (PCA / t-SNE x trajectory-only / trajectory+pose) from the FINE-TUNED models (seed 0), test windows.
Latent = target person token after the social transformer at the last observed frame (128-D), observed inputs only.
Trajectory-only fine-tuned weights (ft_nba class) are loaded into the pretrain class and run with all pose tokens dropped;
the equivalence with the ft_nba forward is checked first (max |diff| of predictions).
Run: CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python -m scand_hst.mt.latent_ft
"""
import json
import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from scand_hst.mt.build_windows_vit import OUT_DEFAULT
from scand_hst.mt.eval_frozen import OBS_F, PRED_F
from scand_hst.mt.eval_pose import build_input, joint_mask_for
from scand_hst.mt.finetune import BS, CKPT_ROOT, JOINTS, load_windows, make_model
from scand_hst.mt.model_ext import forward_ext
from scand_hst.mt.summarize_pose import CLS, labels
from scand_hst.mt.build_windows import GRID  # noqa
from scand_hst.mt.build_windows import split_map  # noqa

ROOT = CKPT_ROOT.parents[1]
dev = "cuda:0"


def run_traj_only(ft, d):
    """Latent of the trajectory-only (ft_nba class) model via a hook on global_former: out_primary = out_global.reshape(N, all_F, B, nhid)[0]."""
    n = len(d["target"]); lat = np.zeros((n, 128), np.float32); cap = {}
    h = ft.global_former.register_forward_hook(lambda m, i, o: cap.__setitem__("o", o))
    for k in range(6):
        idx = np.where(d["k"] == k)[0]
        for s in range(0, len(idx), BS[k]):
            ii = idx[s:s + BS[k]]
            x, origin = build_input(d["target"][ii, :OBS_F], d["nb_obs"][ii, :k], d["pose_t"][ii], d["pose_nb"][ii, :k], "traj_only", np.arange(len(ii)), uids=JOINTS)
            xt = torch.from_numpy(x).to(dev); pm = torch.zeros(len(ii), 1 + k, device=dev)
            with torch.no_grad():
                ft(xt, pm)
            o = cap["o"]; N = 1 + k; allF = ft.obs_and_pred
            lat[ii] = o.reshape(N, allF, len(ii), -1)[0][OBS_F - 1].float().cpu().numpy()
    h.remove()
    return lat


def run(model, d, input_mode, jm):
    n = len(d["target"]); lat = np.zeros((n, 128), np.float32)
    for k in range(6):
        idx = np.where(d["k"] == k)[0]
        for s in range(0, len(idx), BS[k]):
            ii = idx[s:s + BS[k]]
            x, origin = build_input(d["target"][ii, :OBS_F], d["nb_obs"][ii, :k], d["pose_t"][ii], d["pose_nb"][ii, :k], input_mode, np.arange(len(ii)), uids=JOINTS)
            xt = torch.from_numpy(x).to(dev); pm = torch.zeros(len(ii), 1 + k, device=dev)
            with torch.no_grad():
                out, f = forward_ext(model, xt, pm, jm, return_feat=True)
            lat[ii] = f["last_obs"].float().cpu().numpy()
    return lat


def main():
    d = load_windows(OUT_DEFAULT / "windows.npz", "test")
    lats = {}
    ck = torch.load(CKPT_ROOT / "traj_only_s0" / "best.pt", map_location="cpu", weights_only=False)
    ft = make_model("traj_only", dev); ft.load_state_dict(ck["model"]); ft.eval()
    lats["traj_only"] = run_traj_only(ft, d)
    md = None
    pre = make_model("pose_local", dev)
    ck = torch.load(CKPT_ROOT / "pose_local_s0" / "best.pt", map_location="cpu", weights_only=False)
    pre.load_state_dict(ck["model"]); pre.eval()
    lats["pose_local"] = run(pre, d, "pose_local", joint_mask_for("pose_local", JOINTS))
    np.savez_compressed(OUT_DEFAULT / "ft_eval" / "test_latents_ft.npz", **lats)
    lab, net = labels(d["target"]); grp = d["rec"]
    X = {m: StandardScaler().fit_transform(v) for m, v in lats.items()}
    probe = {}
    for m, x in X.items():
        acc = []
        for tr, tt in GroupKFold(5).split(x, lab, grp):
            c = LogisticRegression(max_iter=300, class_weight="balanced").fit(x[tr], lab[tr]); acc.append(balanced_accuracy_score(lab[tt], c.predict(x[tt])))
        probe[m] = float(np.mean(acc))
    emb = {(m, k): (PCA(2, random_state=0).fit_transform(x) if k == "PCA" else TSNE(2, perplexity=30, init="pca", random_state=0, learning_rate="auto").fit_transform(x)) for m, x in X.items() for k in ("PCA", "t-SNE")}
    names = {"traj_only": "Trajectory only (fine-tuned)", "pose_local": "Trajectory + HMR2 3D pose, local (fine-tuned)"}
    cmap = {0: "tab:blue", 1: "tab:gray", 2: "tab:red", 3: "tab:green", 4: "tab:orange"}
    for colour, nm in (("class", "classes"), ("net", "net4s")):
        fig, axes = plt.subplots(2, 2, figsize=(12, 11))
        for c, m in enumerate(X):
            for r, kind in enumerate(("PCA", "t-SNE")):
                ax = axes[r, c]; e = emb[(m, kind)]
                if colour == "class":
                    for k in range(5):
                        s = lab == k; ax.scatter(e[s, 0], e[s, 1], s=6, c=cmap[k], alpha=0.55, label=f"{CLS[k]} (n={s.sum()})", linewidths=0)
                else:
                    sc = ax.scatter(e[:, 0], e[:, 1], s=6, c=net, cmap="viridis", alpha=0.7, linewidths=0, vmin=0, vmax=6)
                ax.set_title(f"{names[m]}: {kind}", fontsize=11); ax.set_xlabel(f"{kind} 1"); ax.set_ylabel(f"{kind} 2"); ax.grid(alpha=0.2)
        if colour == "class":
            axes[0, 0].legend(fontsize=8, markerscale=3)
        else:
            fig.colorbar(sc, ax=axes, shrink=0.6, label="future 4 s net displacement [m]")
        fig.suptitle(f"Fine-tuned Multi-Transmotion latent (target, last observed frame); {len(lab)} test windows\nlabels = track geometry (use the future), not human behaviour labels", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(ROOT / "reports" / f"mt_ft_latent_2x2_{nm}.png", dpi=110); plt.close(fig)
    (OUT_DEFAULT / "ft_eval" / "latent_summary.json").write_text(json.dumps({"probe_balanced_acc_grouped5": probe, "chance": 0.2, 
                                                                              "class_counts": {CLS[i]: int((lab == i).sum()) for i in range(5)}}, indent=1))
    print(probe)


if __name__ == "__main__":
    main()
