"""Where do the wrong avoid calls come from? Person->robot avoid metrics split by how the person moves relative to the robot (HEURISTIC rule-v2 labels).
Same people / classifier as f1_distance_heuristic_variants.py (3,672 MT-matched people, LR C=0.3 balanced, 5-fold recording-grouped CV, threshold 0.5).
Groups (all from the 10 observed frames, classify_behaviour.robot_feats / classify_table.camera_feats):
  approach  : closing speed (rate the person-robot distance shrinks, last 0.8 s): toward robot > +0.2 m/s, away < -0.2 m/s, else level
  direction : person walking direction vs robot driving direction (cosine of the two velocities): same direction > 0.7, head-on < -0.7, crossing otherwise;
              person speed < 0.3 m/s = standing (direction undefined)
  facing    : camera body yaw vs bearing to the robot at the last frame: facing robot cos > 0.7, facing away cos < -0.7, sideways otherwise
Per group: people, true avoid share, share called avoid, precision, recall, F1, false alarms (FP), misses (FN); models STARS (seeds 0-2), Hybrid (0-2),
Hybrid + HST forecast (FC_RUNS, default hybrid_fc_s0). Output reports/error_strata_heuristic.{png,json}.
Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; python stage2/p2r/error_strata_heuristic.py"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, "src"); sys.path.insert(0, "stage2")
from scand_hst.mt import classify_table as ct
from scand_hst.mt.build_windows_vit import OUT_DEFAULT
from scand_hst.mt.classify_behaviour import robot_feats
from common import OUT, load_store, split_indices, target_nodes
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

z = np.load(OUT_DEFAULT / "behaviour_windows.npz"); meta = pd.read_parquet(OUT_DEFAULT / "behaviour_meta.parquet"); Bl = np.load(OUT_DEFAULT / "ft_eval" / "behaviour_latents.npz")
st = load_store(); sp = split_indices(st); er, sl = [], []
for k in ("train", "dev"):
    r, p, _ = target_nodes(st, sp[k]); er += list(r); sl += list(p)
key = {(st["episode"][r], int(st["person_id"][r, p])): i for i, (r, p) in enumerate(zip(er, sl))}
mi = np.array([key.get((e, int(p)), -1) for e, p in zip(meta.episode, meta.person)]); ok = mi >= 0; y = (Bl["yp"][ok] == 0).astype(int); g = z["rec"][ok]
RF = robot_feats(z["target"], z["rec"], z["t0_ns"])[ok]; CUE = ct.camera_feats(meta, z)[ok]
close, pspeed, cosv, face = RF[:, 2], RF[:, 5], RF[:, 11], CUE[:, 0]
GROUPS = {
    "approach": {"toward robot": close > 0.2, "level": (close >= -0.2) & (close <= 0.2), "away from robot": close < -0.2},
    "walking direction vs robot": {"standing": pspeed < 0.3, "same direction": (pspeed >= 0.3) & (cosv > 0.7), "crossing": (pspeed >= 0.3) & (np.abs(cosv) <= 0.7), "head-on": (pspeed >= 0.3) & (cosv < -0.7)},
    "body facing (camera)": {"facing robot": face > 0.7, "sideways": np.abs(face) <= 0.7, "facing away": face < -0.7}}
FC = OUT.parent.parent / "v1_stage2_fc/stage2a"; ld = lambda dd, r: np.vstack([np.load(dd / r / "latents.npz")[s] for s in ("train", "dev")])[mi[ok]]
FCR = os.environ.get("FC_RUNS", "hybrid_fc_s0").split(",")
X = {"STARS": [ld(OUT, f"stars_release_m_s{k}") for k in range(3)], "Hybrid": [ld(OUT, f"hybrid_release_m_s{k}") for k in range(3)], "Hybrid + HST forecast": [ld(FC, r) for r in FCR]}
P = {n: [ct.cv(x, y, g, True)[0] for x in xs] for n, xs in X.items()}
def st_(pr, m):
    tp = int(((pr == 1) & (y == 1) & m).sum()); fp = int(((pr == 1) & (y == 0) & m).sum()); fn = int(((pr == 0) & (y == 1) & m).sum())
    pr_ = tp / (tp + fp) if tp + fp else np.nan; rc = tp / (tp + fn) if tp + fn else np.nan
    return {"precision": pr_, "recall": rc, "F1": (2 * tp / (2 * tp + fp + fn)) if tp + fp + fn else np.nan, "called": float(pr[m].mean()) if m.any() else np.nan, "FP": fp, "FN": fn, "TP": tp}
rows = []
for gname, gs in GROUPS.items():
    for lab, m in gs.items():
        for n, prs in P.items():
            S = [st_(pr, m) for pr in prs]
            rows.append({"grouping": gname, "group": lab, "model": n, "n": int(m.sum()), "true_avoid": int(y[m].sum()), "true_share": float(y[m].mean()) if m.any() else np.nan,
                         **{k: float(np.nanmean([s[k] for s in S])) for k in ("precision", "recall", "F1", "called", "FP", "FN", "TP")}})
T = pd.DataFrame(rows); T.to_csv("reports/error_strata_heuristic.csv", index=False)
pd.set_option("display.width", 200); print(T.round(3).to_string(index=False))
# figure: one row per grouping; left = precision / recall / F1 per group and model; right = true vs called avoid share + FP/FN counts (STARS)
C = {"STARS": "#1f77b4", "Hybrid": "#d62728", "Hybrid + HST forecast": "#ff7f0e"}
fig, ax = plt.subplots(len(GROUPS), 2, figsize=(14, 4.2 * len(GROUPS)), gridspec_kw={"width_ratios": [2.2, 1]})
for r_, (gname, gs) in enumerate(GROUPS.items()):
    labs = list(gs); x = np.arange(len(labs)); W = 0.09; mets = ("precision", "recall", "F1"); hatch = {"precision": "", "recall": "//", "F1": ".."}
    for mi_, met in enumerate(mets):
        for ni, n in enumerate(X):
            v = [T[(T.grouping == gname) & (T.group == l) & (T.model == n)][met].values[0] for l in labs]
            off = (mi_ * len(X) + ni - (len(mets) * len(X) - 1) / 2) * W
            ax[r_, 0].bar(x + off, v, W, color=C[n], hatch=hatch[met], edgecolor="white", label=f"{n} {met}" if r_ == 0 else None)
    ax[r_, 0].set_xticks(x); ax[r_, 0].set_xticklabels([f"{l}\n{gs[l].sum()} people, {int(y[gs[l]].sum())} avoid" for l in labs], fontsize=8.5)
    ax[r_, 0].set_ylim(0, 1.05); ax[r_, 0].grid(axis="y", alpha=.3); ax[r_, 0].set_title(f"{gname}: precision (solid), recall (//), F1 (..)", fontsize=10)
    ts = [y[gs[l]].mean() for l in labs]; cs = [T[(T.grouping == gname) & (T.group == l) & (T.model == "STARS")]["called"].values[0] for l in labs]
    fpv = [T[(T.grouping == gname) & (T.group == l) & (T.model == "STARS")]["FP"].values[0] for l in labs]; fnv = [T[(T.grouping == gname) & (T.group == l) & (T.model == "STARS")]["FN"].values[0] for l in labs]
    ax[r_, 1].bar(x - 0.2, ts, 0.4, color="#d62728", label="truly avoid"); ax[r_, 1].bar(x + 0.2, cs, 0.4, color="#888", label="called avoid (STARS)")
    for i in range(len(labs)): ax[r_, 1].text(i, max(ts[i], cs[i]) + 0.03, f"FP {fpv[i]:.0f}\nFN {fnv[i]:.0f}", ha="center", fontsize=8)
    ax[r_, 1].set_xticks(x); ax[r_, 1].set_xticklabels(labs, fontsize=8.5); ax[r_, 1].set_ylim(0, 1.15); ax[r_, 1].grid(axis="y", alpha=.3)
    ax[r_, 1].set_title("share truly avoid vs called avoid (STARS);\nFP = false alarms, FN = misses (STARS, mean of seeds)", fontsize=9)
ax[0, 0].legend(fontsize=7, ncol=3, loc="upper left"); ax[0, 1].legend(fontsize=8, loc="upper right")
fig.suptitle("Where do the wrong avoid calls come from? HEURISTIC labels (rule-v2; 3,672 people, 490 avoid); LR (C=0.3, balanced), 5-fold recording-grouped CV, threshold 0.5\n"
             "STARS, Hybrid: encoder seeds 0-2 averaged; Hybrid + HST forecast: " + ("seed 0 (original run)" if len(FCR) == 1 else "seeds 0-2"), fontsize=10)
plt.tight_layout(rect=(0, 0, 1, 0.95)); plt.savefig("reports/error_strata_heuristic.png", dpi=120)
json.dump({"fc_runs": FCR, "thresholds": {"closing_mps": 0.2, "standing_speed_mps": 0.3, "cos_direction": 0.7, "cos_facing": 0.7}, "rows": rows}, open("reports/error_strata_heuristic.json", "w"), indent=1, default=float)
