"""Where do the wrong avoid calls come from, with the HEURISTIC label rule-v3 + veto? Hybrid + visual cues only (encoder seeds 0-2 averaged).
People / classifier as compare_encoders_heuristic.py LABEL=v3veto: 3,672 MT-matched people, LR C=0.3 balanced, 5-fold recording-grouped CV, threshold 0.5.
Label rule-v3 + veto: rule-v2 OR head-on walker (speed >= 0.3 m/s, velocity cosine with robot < -0.7) closer than 5 m; NOT avoid if HMR2 body facing cosine < -0.5
or walking the robot's way (speed >= 0.3, cosine > 0.7). Groups (camera track, last 0.8 s / last body yaw in the 2 s window): approach (closing speed +-0.2 m/s),
walking direction vs robot (standing < 0.3 m/s; same > 0.7; head-on < -0.7; crossing), body facing (cos > 0.5 facing robot, < -0.5 facing away, else sideways).
Output reports/error_strata_v3veto.{png,csv}. Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; python stage2/p2r/error_strata_v3veto.py"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "src"); sys.path.insert(0, "stage2")
from scand_hst.mt import classify_table as ct
from scand_hst.mt.build_windows_vit import OUT_DEFAULT
from scand_hst.mt.classify_behaviour import robot_feats
from scand_hst.mt.retrack_vitdet import OUT as TRK
from common import OUT, load_store, split_indices, target_nodes
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
z = np.load(OUT_DEFAULT / "behaviour_windows.npz"); meta = pd.read_parquet(OUT_DEFAULT / "behaviour_meta.parquet"); Bl = np.load(OUT_DEFAULT / "ft_eval" / "behaviour_latents.npz")
st = load_store(); sp = split_indices(st); er, sl = [], []
for k in ("train", "dev"):
    r, p, _ = target_nodes(st, sp[k]); er += list(r); sl += list(p)
key = {(st["episode"][r], int(st["person_id"][r, p])): i for i, (r, p) in enumerate(zip(er, sl))}
mi = np.array([key.get((e, int(p)), -1) for e, p in zip(meta.episode, meta.person)]); ok = mi >= 0; y2 = (Bl["yp"][ok] == 0).astype(bool); g = z["rec"][ok]
RF = robot_feats(z["target"], z["rec"], z["t0_ns"])[ok]; close, pspd, cosv, dist = RF[:, 2], RF[:, 5], RF[:, 11], RF[:, 0]
bf = np.full(int(ok.sum()), np.nan); cache = {}
for j, i in enumerate(np.where(ok)[0]):
    rec = int(z["rec"][i])
    if rec not in cache: d_ = pd.read_parquet(TRK / f"rec{rec}" / "tracks.parquet"); cache[rec] = {k_: g_.sort_values("t_ns") for k_, g_ in d_.groupby("vtrack")}
    tr_ = cache[rec].get(int(z["track"][i]))
    if tr_ is None: continue
    w = tr_[(tr_.t_ns >= z["t0_ns"][i]) & (tr_.t_ns <= z["t0_ns"][i] + int(1.8e9)) & np.isfinite(tr_.body_yaw)]
    if len(w): r_ = w.iloc[-1]; bf[j] = np.cos(r_.body_yaw + r_.rob_a - np.arctan2(r_.rob_y - r_.py, r_.rob_x - r_.px))
sameway = (pspd >= 0.3) & (cosv > 0.7); headon = (pspd >= 0.3) & (cosv < -0.7)
y = ((y2 | (headon & (dist < 5))) & ~(np.isnan(bf) | (bf < -0.5) | sameway)).astype(int); print("rule-v3 + veto avoid", y.sum(), "of", len(y))
CUE = ct.camera_feats(meta, z)[ok]; X = [np.hstack([np.vstack([np.load(OUT / f"hybrid_release_m_s{k}" / "latents.npz")[s] for s in ("train", "dev")])[mi[ok]], CUE]) for k in range(3)]
P = [ct.cv(x, y, g, True)[0] for x in X]
GROUPS = {"approach": {"toward robot": close > 0.2, "level": (close >= -0.2) & (close <= 0.2), "away from robot": close < -0.2},
          "walking direction vs robot": {"standing": pspd < 0.3, "same direction": sameway, "crossing": (pspd >= 0.3) & (np.abs(cosv) <= 0.7), "head-on": headon},
          "body facing (camera, ±0.5)": {"facing robot": bf > 0.5, "sideways": np.abs(bf) <= 0.5, "facing away": bf < -0.5}}
def st_(pr, m):
    tp = int(((pr == 1) & (y == 1) & m).sum()); fp = int(((pr == 1) & (y == 0) & m).sum()); fn = int(((pr == 0) & (y == 1) & m).sum())
    return {"precision": tp / (tp + fp) if tp + fp else np.nan, "recall": tp / (tp + fn) if tp + fn else np.nan, "F1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan,
            "called": float(pr[m].mean()) if m.any() else np.nan, "FP": fp, "FN": fn, "TP": tp}
rows = []
for gn, gs in {"all people": {"all": np.ones(len(y), bool)}, **GROUPS}.items():
    for lab, m in gs.items():
        S = [st_(pr, m) for pr in P]
        rows.append({"grouping": gn, "group": lab, "n": int(m.sum()), "true_avoid": int(y[m].sum()), "true_share": float(y[m].mean()) if m.any() else np.nan, **{k: float(np.nanmean([s[k] for s in S])) for k in ("precision", "recall", "F1", "called", "FP", "FN", "TP")}})
T = pd.DataFrame(rows); T.to_csv("reports/error_strata_v3veto.csv", index=False); pd.set_option("display.width", 200); print(T.round(3).to_string(index=False))
fig, ax = plt.subplots(len(GROUPS), 2, figsize=(13, 4.2 * len(GROUPS)), gridspec_kw={"width_ratios": [1.6, 1]})
for r_, (gn, gs) in enumerate(GROUPS.items()):
    labs = list(gs); x = np.arange(len(labs)); sel = lambda l, k: T[(T.grouping == gn) & (T.group == l)][k].values[0]
    for mi_, (met, col, hat) in enumerate((("precision", "#2ca02c", ""), ("recall", "#2ca02c", "//"), ("F1", "#2ca02c", ".."))):
        ax[r_, 0].bar(x + (mi_ - 1) * 0.26, [sel(l, met) for l in labs], 0.26, color=col, alpha=[1, 0.75, 0.5][mi_], hatch=hat, edgecolor="white", label=met if r_ == 0 else None)
        for i, l in enumerate(labs):
            v = sel(l, met)
            if np.isfinite(v): ax[r_, 0].text(i + (mi_ - 1) * 0.26, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    ax[r_, 0].set_xticks(x); ax[r_, 0].set_xticklabels([f"{l}\n{gs[l].sum()} people, {int(y[gs[l]].sum())} avoid" for l in labs], fontsize=8.5); ax[r_, 0].set_ylim(0, 1.08); ax[r_, 0].grid(axis="y", alpha=.3)
    ax[r_, 0].set_title(f"{gn}: precision (solid), recall (//), F1 (..)", fontsize=10)
    ts = [y[gs[l]].mean() if gs[l].any() else 0 for l in labs]; cs = [sel(l, "called") for l in labs]
    ax[r_, 1].bar(x - 0.2, ts, 0.4, color="#000", label="truly avoid" if r_ == 0 else None); ax[r_, 1].bar(x + 0.2, cs, 0.4, color="#2ca02c", label="called avoid" if r_ == 0 else None)
    for i, l in enumerate(labs): ax[r_, 1].text(i, max(ts[i], cs[i]) + 0.03, f"FP {sel(l, 'FP'):.0f} / FN {sel(l, 'FN'):.0f}", ha="center", fontsize=8)
    ax[r_, 1].set_xticks(x); ax[r_, 1].set_xticklabels(labs, fontsize=8.5); ax[r_, 1].set_ylim(0, 1.12); ax[r_, 1].grid(axis="y", alpha=.3); ax[r_, 1].set_title("share truly avoid vs called avoid; FP = false alarms, FN = misses", fontsize=9)
ax[0, 0].legend(fontsize=8, loc="upper right"); ax[0, 1].legend(fontsize=8, loc="upper right")
fig.suptitle(f"Where do the wrong avoid calls come from? Hybrid + visual cues, HEURISTIC label rule-v3 + veto ({len(y):,} people, {y.sum()} avoid)\nLR (C=0.3, balanced), 5-fold recording-grouped CV, threshold 0.5; encoder seeds 0-2 averaged", fontsize=10)
plt.tight_layout(rect=(0, 0, 1, 0.95)); plt.savefig("reports/error_strata_v3veto.png", dpi=120)
