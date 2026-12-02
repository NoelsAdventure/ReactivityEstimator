"""Paired statistics for the pose-cue test + latent-space figure (2x2: PCA / t-SNE x trajectory-only / trajectory+pose).

Latent = target-person token after the social transformer at the last observed frame (128-D, observed inputs only).
Colour labels are GEOMETRY of the tracked window (not human behaviour labels): from observed heading vs future heading and
4 s future net displacement:  stop (net < 1 m) | turn left / turn right (heading change > 45 deg) | straight (> 0.8 m/s) | slow.
Run: PYTHONPATH=src python -m scand_hst.mt.summarize_pose [--latent-mode pose_local]
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from scand_hst.mt.build_windows_vit import OUT_DEFAULT

ROOT = Path(__file__).resolve().parents[3]
H = {1: 4, 2: 9, 3: 14, 4: 19}
CLS = ["straight", "slow", "stop", "turn left", "turn right"]


def labels(tgt):
    p = tgt
    v = p[:, 9] - p[:, 4]
    sp = np.linalg.norm(v, axis=-1) / 1.0
    h0 = np.arctan2(v[:, 1], v[:, 0])
    f = p[:, -1] - p[:, 9]
    h1 = np.arctan2(f[:, 1], f[:, 0])
    dh = (h1 - h0 + np.pi) % (2 * np.pi) - np.pi
    net = np.linalg.norm(f, axis=-1)
    lab = np.full(len(p), 1)  # slow
    lab[(sp > 0.8) & (net > 3.0)] = 0
    lab[net < 1.0] = 2
    lab[(np.abs(dh) > np.deg2rad(45)) & (net >= 1.0) & (sp > 0.5)] = np.where(dh[(np.abs(dh) > np.deg2rad(45)) & (net >= 1.0) & (sp > 0.5)] > 0, 3, 4)
    return lab, net


def boot(delta, rec, n=2000, seed=0):
    rng = np.random.default_rng(seed); u = np.unique(rec)
    s = np.array([delta[rec == r].sum() for r in u]); c = np.array([(rec == r).sum() for r in u])
    b = [s[i].sum() / c[i].sum() for i in (rng.integers(0, len(u), len(u)) for _ in range(n))]
    return [float(x) for x in np.percentile(b, [2.5, 97.5])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(OUT_DEFAULT))
    ap.add_argument("--latent-mode", default="pose_local")
    ap.add_argument("--feat", default="last_obs")
    a = ap.parse_args()
    d = Path(a.dir); pe = d / "pose_eval"
    z = np.load(d / "windows.npz"); split = z["split"]; te = split == "test"
    modes = [p.stem for p in pe.glob("*.npz") if not p.stem.startswith("latents_")]
    M = {m: np.load(pe / f"{m}.npz") for m in modes}
    rec = M["traj_only"]["rec"][te]
    out = {"windows": {"test": int(te.sum()), "tracks_test": int(len(set(zip(z['rec'][te], z['track'][te])))), "recordings_test": int(len(set(rec.tolist())))}, "modes": {}, "paired": {}}
    for m in modes:
        e = M[m]
        out["modes"][m] = {"oracle_minADE20": float(e["oracle_ade"][te].mean()), "oracle_minFDE20": float(e["oracle_fde"][te].mean()), "oracle_ADE_ci": boot(e["oracle_ade"][te], rec),
                           "mean20_ADE": float(e["mean_err_t"][te].mean()), "mean20_FDE": float(e["mean_err_t"][te][:, -1].mean()),
                           "oracle_err_at_s": {s: float(e["oracle_err_t"][te][:, i].mean()) for s, i in H.items()}}
    out["modes"]["const_velocity"] = {"ADE": float(M["traj_only"]["cv_err_t"][te].mean()), "FDE": float(M["traj_only"]["cv_err_t"][te][:, -1].mean()), "ADE_ci": boot(M["traj_only"]["cv_err_t"][te].mean(1), rec)}
    pairs = [("pose_local", "traj_only"), ("pose_local", "zeros17"), ("pose_local", "pose_local_shuf"), ("pose_global", "traj_only"), ("pose_global", "global_rigid"), ("pose_global", "pose_global_shuf"),
             ("global_rigid", "traj_only"), ("pelvis_global", "traj_only"), ("pelvis_local", "traj_only"), ("pose_local", "pelvis_local")]
    for x, y in pairs:
        if x in M and y in M:
            dl = (M[x]["oracle_ade"] - M[y]["oracle_ade"])[te]; dm = (M[x]["mean_err_t"].mean(1) - M[y]["mean_err_t"].mean(1))[te]
            out["paired"][f"{x} - {y}"] = {"d_oracle_ADE": float(dl.mean()), "ci95": boot(dl, rec), "frac_windows_x_better": float((dl < 0).mean()), "d_mean20_ADE": float(dm.mean()), "mean20_ci95": boot(dm, rec)}
    (d / "pose_eval" / "summary.json").write_text(json.dumps(out, indent=1))

    # ---- latents
    L = {m: np.load(pe / f"latents_{m}.npz") for m in ("traj_only", a.latent_mode)}
    idx = L["traj_only"]["idx"]
    lab, net = labels(z["target"][idx])
    grp = z["rec"][idx]
    cnt = {CLS[i]: int((lab == i).sum()) for i in range(5)}
    out["latent"] = {"feature": a.feat, "mode": a.latent_mode, "class_counts_test": cnt, "probe": {}}
    cols = {"traj_only": "Trajectory only", a.latent_mode: f"Trajectory + visual cues (HMR2 3D pose, {a.latent_mode.replace('pose_', '')})"}
    X = {m: StandardScaler().fit_transform(L[m][a.feat]) for m in L}
    for m, x in X.items():  # recording-grouped logistic probe on geometry labels (descriptive)
        accs = []
        for tr, tt in GroupKFold(5).split(x, lab, grp):
            clf = LogisticRegression(max_iter=300, class_weight="balanced").fit(x[tr], lab[tr]); accs.append(balanced_accuracy_score(lab[tt], clf.predict(x[tt])))
        out["latent"]["probe"][m] = {"balanced_acc_5fold_group": float(np.mean(accs)), "chance": 1 / len(np.unique(lab))}
    emb = {}
    for m, x in X.items():
        emb[(m, "PCA")] = PCA(2, random_state=0).fit_transform(x)
        emb[(m, "t-SNE")] = TSNE(2, perplexity=30, init="pca", random_state=0, learning_rate="auto").fit_transform(x)
    cmap = {0: "tab:blue", 1: "tab:gray", 2: "tab:red", 3: "tab:green", 4: "tab:orange"}
    for colour, name in (("class", "classes"), ("net", "net4s")):
        fig, axes = plt.subplots(2, 2, figsize=(12, 11))
        for c, m in enumerate(X):
            for r, kind in enumerate(("PCA", "t-SNE")):
                ax = axes[r, c]; e = emb[(m, kind)]
                if colour == "class":
                    for k in range(5):
                        s = lab == k
                        ax.scatter(e[s, 0], e[s, 1], s=6, c=cmap[k], alpha=0.55, label=f"{CLS[k]} (n={s.sum()})", linewidths=0)
                else:
                    sc = ax.scatter(e[:, 0], e[:, 1], s=6, c=net, cmap="viridis", alpha=0.7, linewidths=0, vmin=0, vmax=6)
                ax.set_title(f"{cols[m]}: {kind}", fontsize=11); ax.set_xlabel(f"{kind} 1"); ax.set_ylabel(f"{kind} 2"); ax.grid(alpha=0.2)
        if colour == "class":
            axes[0, 0].legend(fontsize=8, markerscale=3, loc="best")
        else:
            fig.colorbar(sc, ax=axes, shrink=0.6, label="future 4 s net displacement [m]")
        fig.suptitle(f"Frozen Multi-Transmotion latent (target, after social transformer, {a.feat}); {len(idx)} test windows, ViTDet-H+HMR2 tracks\nlabels = track geometry, not human behaviour labels", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        p = ROOT / "reports" / f"mt_latent_2x2_{name}.png"; fig.savefig(p, dpi=110); plt.close(fig); print("saved", p)
    (d / "pose_eval" / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"modes": {k: (round(v.get("oracle_minADE20", v.get("ADE")), 3)) for k, v in out["modes"].items()}, "paired": {k: (round(v["d_oracle_ADE"], 3), [round(c, 3) for c in v["ci95"]], round(v["frac_windows_x_better"], 2)) for k, v in out["paired"].items()}, "latent": out["latent"]}, indent=1))


if __name__ == "__main__":
    main()
