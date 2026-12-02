"""Tables and figures for the fine-tuning experiment (test windows; reads ft_eval/*.npz written by eval_finetuned.py).

Run: PYTHONPATH=src python -m scand_hst.mt.summarize_ft
Outputs: v1_mt_vit/ft_eval/summary.json, reports/mt_ft_horizon.png, reports/mt_ft_examples_{a,b}.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scand_hst.mt.build_windows_vit import OUT_DEFAULT
from scand_hst.mt.eval_frozen import DT, OBS_F, cv_pred
from scand_hst.mt.finetune import CKPT_ROOT, load_windows

ROOT = Path(__file__).resolve().parents[3]
EV = OUT_DEFAULT / "ft_eval"
H = {1: 4, 2: 9, 3: 14, 4: 19}


def boot(delta, rec, n=2000, seed=0):
    rng = np.random.default_rng(seed); u = np.unique(rec)
    s = np.array([delta[rec == r].sum() for r in u]); c = np.array([(rec == r).sum() for r in u])
    b = [s[i].sum() / c[i].sum() for i in (rng.integers(0, len(u), len(u)) for _ in range(n))]
    return [float(x) for x in np.percentile(b, [2.5, 97.5])]


def geometry(tgt, nb):
    p = tgt
    sp = np.linalg.norm(p[:, 9] - p[:, 4], axis=-1)
    h0 = np.arctan2(*(p[:, 9] - p[:, 4])[:, ::-1].T)
    f = p[:, -1] - p[:, 9]
    dh = np.abs((np.arctan2(f[:, 1], f[:, 0]) - h0 + np.pi) % (2 * np.pi) - np.pi)
    net = np.linalg.norm(f, axis=-1)
    dnb = np.linalg.norm(nb[:, :, 9] - p[:, None, 9], axis=-1)
    near = np.nanmin(np.where(np.isnan(dnb), np.inf, dnb), axis=1) < 2.0
    return {"straight": (dh < np.deg2rad(20)) & (sp > 0.8) & (net > 3.0), "turn": (dh > np.deg2rad(45)) & (sp > 0.5) & (net > 2.0),
            "stop": (sp > 0.6) & (net < 1.0), "near": near & (sp > 0.5)}


def main():
    d = load_windows(OUT_DEFAULT / "windows.npz", "test")
    rec = d["rec"]
    files = {p.name[len("test_"):-4]: np.load(p) for p in EV.glob("test_*__*.npz")}
    tags = sorted({k.split("__")[0] for k in files})
    out = {"test": {"windows": int(len(rec)), "tracks": int(len(set(zip(rec.tolist(), d["track"].tolist())))), "recordings": int(len(set(rec.tolist())))}, "rows": {}, "paired": {}}
    # reference: constant velocity (same for every file) and frozen (zero-shot) pretrained from eval_pose
    any_f = next(iter(files.values()))
    cv = any_f["cv_err_t"]
    out["rows"]["const_velocity"] = {"ADE": float(cv.mean()), "ADE_ci": boot(cv.mean(1), rec), "FDE": float(cv[:, -1].mean()), "err_at_s": {s: float(cv[:, i].mean()) for s, i in H.items()}}
    zs = OUT_DEFAULT / "pose_eval"
    te = np.load(OUT_DEFAULT / "windows.npz")["split"] == "test"
    for name, f in (("frozen_traj_only(zero-pose tokens)", "traj_only"), ("frozen_pose_local(17 joints)", "pose_local"), ("frozen_pose_global(17 joints)", "pose_global")):
        z = np.load(zs / f"{f}.npz")
        out["rows"][name] = {"minADE20": float(z["oracle_ade"][te].mean()), "minFDE20": float(z["oracle_fde"][te].mean()), "ADE_ci": boot(z["oracle_ade"][te], rec),
                             "mean20_ADE": float(z["mean_err_t"][te].mean()), "best_hyp_err_at_s": {s: float(z["oracle_err_t"][te][:, i].mean()) for s, i in H.items()}}
    for key, z in files.items():
        out["rows"][key] = {"minADE20": float(z["oracle_ade"].mean()), "minFDE20": float(z["oracle_fde"].mean()), "ADE_ci": boot(z["oracle_ade"], rec), "FDE_ci": boot(z["oracle_fde"], rec),
                            "mean20_ADE": float(z["mean_err_t"].mean()), "mean20_FDE": float(z["mean_err_t"][:, -1].mean()),
                            "best_hyp_err_at_s": {s: float(z["oracle_err_t"][:, i].mean()) for s, i in H.items()}, "mean20_err_at_s": {s: float(z["mean_err_t"][:, i].mean()) for s, i in H.items()}}
    # seed aggregation for traj_only
    for mode in ("traj_only", "pose_local", "pose_global"):
        v = [files[f"{t}__{mode}"]["oracle_ade"].mean() for t in tags if t.rsplit("_s", 1)[0] == mode and f"{t}__{mode}" in files]
        if len(v) > 1:
            out["rows"][f"{mode}_seeds"] = {"n_seeds": len(v), "minADE20_mean": float(np.mean(v)), "minADE20_min": float(np.min(v)), "minADE20_max": float(np.max(v))}

    def pair(x, y):
        if x in files and y in files:
            dl = files[x]["oracle_ade"] - files[y]["oracle_ade"]; df = files[x]["oracle_fde"] - files[y]["oracle_fde"]
            out["paired"][f"{x} - {y}"] = {"d_minADE20": float(dl.mean()), "ci95": boot(dl, rec), "d_minFDE20": float(df.mean()), "fde_ci95": boot(df, rec), "frac_windows_x_better": float((dl < 0).mean())}
    pair("pose_local_s0__pose_local", "traj_only_s0__traj_only"); pair("pose_global_s0__pose_global", "traj_only_s0__traj_only")
    pair("pose_local_s0__pose_local", "pose_local_s0__pose_local_shuf"); pair("pose_local_s0__pose_local", "pose_local_s0__zeros17")
    pair("pose_global_s0__pose_global", "pose_global_s0__pose_global_shuf"); pair("pose_global_s0__pose_global", "pose_global_s0__global_rigid"); pair("pose_global_s0__pose_global", "pose_global_s0__zeros17")
    pair("pose_local_s0__pose_local", "pose_global_s0__pose_global")
    # ground-truth motion distribution
    g = d["target"][:, OBS_F - 1:]
    path = np.cumsum(np.linalg.norm(np.diff(g, axis=1), axis=-1), 1); net = np.linalg.norm(g - g[:, :1], axis=-1)
    q = lambda a: np.percentile(a, [10, 25, 50, 75, 90]).round(2).tolist()
    out["gt_path_quantiles_p10_25_50_75_90"] = {f"{s}s": q(path[:, int(s / DT) - 1]) for s in (1, 2, 3, 4)}
    out["gt_net_quantiles_p10_25_50_75_90"] = {f"{s}s": q(net[:, int(s / DT)]) for s in (1, 2, 3, 4)}
    hist = {t: json.loads((CKPT_ROOT / t / "history.json").read_text()) for t in tags}
    out["training"] = {t: {"best_epoch": int(np.argmin([h["val_minADE20"] for h in hs if h["epoch"] >= 0])), "best_val_minADE20": float(min(h["val_minADE20"] for h in hs if h["epoch"] >= 0)),
                           "epochs_run": len([h for h in hs if h["epoch"] >= 0]), "init_val_minADE20": hs[0]["val_minADE20"]} for t, hs in hist.items()}
    (EV / "summary.json").write_text(json.dumps(out, indent=1))

    # ---- horizon curves
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5)); t_s = (np.arange(1, 21) * DT)
    ax[0].plot(t_s, cv.mean(0), "--", color="tab:orange", label="constant velocity")
    colours = {"traj_only_s0__traj_only": "tab:blue", "pose_local_s0__pose_local": "tab:green", "pose_global_s0__pose_global": "tab:red"}
    for key, c in colours.items():
        if key in files:
            ax[0].plot(t_s, files[key]["oracle_err_t"].mean(0), color=c, label=f"{key.split('__')[0]} (best-ADE hypothesis, oracle)")
            ax[1].plot(t_s, files[key]["mean_err_t"].mean(0), color=c, label=f"{key.split('__')[0]} (mean of 20)")
    ax[1].plot(t_s, cv.mean(0), "--", color="tab:orange", label="constant velocity")
    for a_, t in zip(ax, ("Oracle best-of-20 error vs horizon (fine-tuned)", "Single prediction (mean of 20) error vs horizon")):
        a_.set_xlabel("horizon [s]"); a_.set_ylabel("displacement error [m]"); a_.set_title(t, fontsize=10); a_.grid(alpha=0.3); a_.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(ROOT / "reports" / "mt_ft_horizon.png", dpi=110); plt.close(fig)

    # ---- trajectory overlays on identical windows; windows picked by quantiles of the traj_only FT error inside each category
    zt = np.load(OUT_DEFAULT / "windows.npz"); tm = zt["split"] == "test"
    t0 = zt["t0_ns"][tm]; DS = OUT_DEFAULT.parent
    preds = {k: np.load(EV / f"test_pred_{k}.npz")["pred"].astype(np.float32) for k in ("traj_only_s0", "pose_local_s0", "pose_global_s0") if (EV / f"test_pred_{k}.npz").exists()}
    ref = "traj_only_s0"
    if ref not in preds:
        return
    err_ref = files[f"{ref}__traj_only"]["oracle_ade"]
    cats = geometry(d["target"], d["nb_obs"])
    odoms = {}
    rng = np.random.default_rng(0)
    for fig_name, names in (("a", ["straight", "turn"]), ("b", ["stop", "near"])):
        picks = []
        for c in names:
            sel = np.where(cats[c])[0]
            order = sel[np.argsort(err_ref[sel])]
            picks += [(c, "median error", order[len(order) // 2]), (c, "95th-percentile error", order[int(0.95 * (len(order) - 1))])]
        mods = [m for m in ("traj_only_s0", "pose_local_s0", "pose_global_s0") if m in preds]
        fig, axes = plt.subplots(len(picks), len(mods), figsize=(5.2 * len(mods), 4.4 * len(picks)), squeeze=False)
        for r, (c, lab, w) in enumerate(picks):
            o = d["target"][w, OBS_F - 1]; rc = int(rec[w])
            if rc not in odoms:
                odoms[rc] = np.load(DS / "v1_bulk" / f"rec{rc}" / "odom.npz")["odom"]
            od = odoms[rc]; ta = t0[w] * 1e-9; sl = (od[:, 0] * 1e-9 >= ta) & (od[:, 0] * 1e-9 <= ta + 5.8)
            for cidx, m in enumerate(mods):
                ax_ = axes[r, cidx]; ph = preds[m][w]  # centred
                dd = np.linalg.norm(ph - (d["target"][w, OBS_F:] - o)[None], axis=-1); best = dd.mean(1).argmin()
                for h in ph:
                    ax_.plot(*(h + o).T, color="0.82", lw=0.7, zorder=1)
                ax_.plot(*(ph[best] + o).T, color="tab:red", lw=2, label="best-ADE hypothesis (oracle)", zorder=3)
                ax_.plot(*(ph.mean(0) + o).T, color="tab:purple", lw=1.4, label="mean of 20", zorder=3)
                ax_.plot(*cv_pred(d["target"][w:w + 1, :OBS_F])[0].T, "--", color="tab:orange", lw=2, label="const. velocity", zorder=3)
                ax_.plot(*d["target"][w, :OBS_F].T, "-o", color="tab:blue", ms=3, label="observed 2 s", zorder=4)
                ax_.plot(*d["target"][w, OBS_F - 1:].T, "-", color="tab:green", lw=2.5, label="ground truth 4 s", zorder=4)
                for ts in (1, 2, 3, 4):
                    p_ = d["target"][w, OBS_F - 1 + int(ts / DT)]; ax_.plot(*p_, "o", color="tab:green", ms=4, zorder=5); ax_.annotate(f"{ts}s", p_, fontsize=7, xytext=(3, 3), textcoords="offset points")
                ax_.plot(od[sl, 1], od[sl, 2], ":", color="k", lw=1.8, label="robot odom", zorder=2)
                ax_.set_aspect("equal"); ax_.grid(alpha=0.3); ax_.set_xlabel("x odom [m]"); ax_.set_ylabel("y odom [m]")
                ax_.set_title(f"{m.rsplit('_s', 1)[0]} | {c}, {lab}\nminADE20 {dd.mean(1).min():.2f} m (rec{rc})", fontsize=9)
                if r == 0 and cidx == 0:
                    ax_.legend(fontsize=7)
        fig.suptitle("Fine-tuned Multi-Transmotion on identical held-out test windows (ViTDet-H+HMR2 tracks); grey = 20 hypotheses; windows chosen by traj_only error quantile", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.98)); fig.savefig(ROOT / "reports" / f"mt_ft_examples_{fig_name}.png", dpi=95); plt.close(fig)
    print(json.dumps({k: (v.get("minADE20", v.get("ADE"))) for k, v in out["rows"].items() if isinstance(v, dict)}, indent=1))


if __name__ == "__main__":
    main()
