"""Overlay figures: observed track, ground truth, 20 hypotheses, constant velocity, robot odom path (metres, equal axes).

Picks, per behaviour category, one low-error and one high-error test window (by oracle minADE of the chosen model).
Categories are descriptive geometry labels of the TRACKED window, not behaviour ground truth:
  straight  net heading change over the future < 20 deg and speed > 0.8 m/s
  turn      heading change obs->future end > 45 deg
  stop      speed in the last obs second > 0.8 m/s, future net displacement < 1.0 m
  near      a neighbour within 2 m of the target at the last observed frame
Run: PYTHONPATH=src python -m scand_hst.mt.plot_examples --model pretrain
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scand_hst.mt.eval_frozen import DT, OBS_F, PRED_F, cv_pred

ROOT = Path(__file__).resolve().parents[3]
DS = ROOT.parent / "datasets" / "scand_stars_aligned"
import os
OUT = Path(os.environ.get("MT_DIR", DS / "v1_mt"))


def ang(v):
    return np.arctan2(v[..., 1], v[..., 0])


def categories(tgt, nb):
    p = tgt
    sp_obs = np.linalg.norm(p[:, OBS_F - 1] - p[:, OBS_F - 6], axis=-1) / (5 * DT)
    h_obs = ang(p[:, OBS_F - 1] - p[:, OBS_F - 6])
    h_fut = ang(p[:, -1] - p[:, OBS_F - 1])
    dh = np.abs((h_fut - h_obs + np.pi) % (2 * np.pi) - np.pi)
    net = np.linalg.norm(p[:, -1] - p[:, OBS_F - 1], axis=-1)
    dnb = np.linalg.norm(nb[:, :, OBS_F - 1] - p[:, None, OBS_F - 1], axis=-1)
    near = np.nanmin(np.where(np.isnan(dnb), np.inf, dnb), axis=1) < 2.0
    return {"straight": (dh < np.deg2rad(20)) & (sp_obs > 0.8) & (net > 3.0),
            "turn": (dh > np.deg2rad(45)) & (sp_obs > 0.5) & (net > 2.0),
            "stop": (sp_obs > 0.8) & (net < 1.0),
            "near": near & (sp_obs > 0.5)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="pretrain")
    ap.add_argument("--out", default=str(ROOT / "reports" / "mt_examples_{model}.png"))
    a = ap.parse_args()
    z = np.load(OUT / "windows.npz")
    m = np.load(OUT / f"metrics_{a.model}.npz")
    pr = np.load(OUT / f"pred_{a.model}_test.npz")
    idx, pred = pr["idx"], pr["pred"].astype(np.float32)
    tgt, nb = z["target"][idx], z["nb_obs"][idx]
    ade = m["oracle_ade"][idx]
    cats = categories(tgt, nb)
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    odoms = {}
    for c, name in enumerate(cats):
        sel = np.where(cats[name])[0]
        if len(sel) == 0:
            continue
        order = sel[np.argsort(ade[sel])]
        picks = {"low error": order[len(order) // 20], "high error": order[-max(1, len(order) // 20)]}
        for r, (lab, w) in enumerate(picks.items()):
            ax = axes[r, c]
            o = tgt[w, OBS_F - 1]
            gi = idx[w]
            rec, t0 = int(z["rec"][gi]), int(z["t0_ns"][gi])
            for h in pred[w]:
                ax.plot(*(h + o).T, color="0.8", lw=0.8, zorder=1)
            ax.plot(*(pred[w].mean(0) + o).T, color="tab:red", lw=1.5, label="mean of 20", zorder=3)
            ax.plot(*cv_pred(tgt[w:w + 1, :OBS_F])[0].T, "--", color="tab:orange", lw=2, label="const. velocity", zorder=3)
            ax.plot(*tgt[w, :OBS_F].T, "-o", color="tab:blue", ms=3, label="observed 2 s", zorder=4)
            ax.plot(*tgt[w, OBS_F - 1:].T, "-", color="tab:green", lw=2.5, label="ground truth 4 s", zorder=4)
            for t_s in (1, 2, 3, 4):
                p_t = tgt[w, OBS_F - 1 + int(t_s / DT)]
                ax.plot(*p_t, "o", color="tab:green", ms=5, zorder=5); ax.annotate(f"{t_s}s", p_t, fontsize=8, xytext=(3, 3), textcoords="offset points")
            for k in range(nb.shape[1]):
                if not np.isnan(nb[w, k, 0, 0]):
                    ax.plot(*nb[w, k].T, "-", color="0.4", lw=1, alpha=0.7)
            if rec not in odoms:
                odoms[rec] = np.load(DS / "v1_bulk" / f"rec{rec}" / "odom.npz")["odom"]
            od = odoms[rec]; tt = od[:, 0] * 1e-9; t_a = t0 * 1e-9
            sl = (tt >= t_a) & (tt <= t_a + 5.8)
            ax.plot(od[sl, 1], od[sl, 2], ":", color="k", lw=2, label="robot odom", zorder=2)
            ax.set_aspect("equal"); ax.grid(alpha=0.3)
            ax.set_title(f"{name} / {lab}: minADE20 {ade[w]:.2f} m (rec{rec})", fontsize=10)
            ax.set_xlabel("x odom [m]"); ax.set_ylabel("y odom [m]")
            if r == 0 and c == 0:
                ax.legend(fontsize=7, loc="best")
    fig.suptitle(f"Frozen Multi-Transmotion ({a.model}), SCAND LiDAR tracks, test recordings; grey = 20 hypotheses", fontsize=13)
    fig.tight_layout()
    path = a.out.format(model=a.model)
    fig.savefig(path, dpi=110)
    print("saved", path)
    print({k: int(v.sum()) for k, v in cats.items()}, "test windows:", len(idx))


if __name__ == "__main__":
    main()
