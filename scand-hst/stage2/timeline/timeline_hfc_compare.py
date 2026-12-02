"""Hybrid vs Hybrid + HST forecast over time (same as timeline_fc_compare.py, encoder seed 0 of each)."""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
"""STARS vs STARS + HST forecast over time on the timeline cohort (230 survey people, human avoid labels): P(avoid) after the probe (rule-v2 labels, 3 heads, encoder seed 0 of each), then
(a) mean score of human-avoid vs not-avoid people by time relative to the labelled clip start, (b) AUROC (avoid vs not, per person, mean score in the time bin) and (c) detection rate = share of human-avoid people whose score in the bin
exceeds a threshold that only 10% of not-avoid windows exceed (same false-alarm rate for both models). Usage: SNS_DIR=sns_native_all_filled PYTHONPATH=src:stage2 python stage2/timeline_fc_compare.py (venv scand-hst)"""
import os, sys
from pathlib import Path
os.environ.setdefault("SNS_DIR", "sns_native_all_filled")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(_SELF.parents[1]))
from common import OUT, WS
import all399_eval as A
FC = OUT.parent.parent / "v1_stage2_fc/stage2a"; W = OUT / "timeline_filled"
pp = pd.read_csv(OUT.parent / "timeline/people.csv"); w = pd.read_csv(W / "windows.csv")
def score(d, run, hl):
    lat = np.load(d / run / "latents.npz"); S = [A.pred_k(A.fit_probe_k(lat["train"], A.Y["person"]["train"], lat["dev"], A.Y["person"]["dev"], h, 2)[0], hl)[:, 1] for h in range(3)]; return np.mean(S, 0)
w["Hybrid"] = score(OUT, "hybrid_release_m_s0", np.load(OUT / "hybrid_release_m_s0/human_latents_timeline_filled.npy")); w["Hybrid + HST forecast"] = score(FC, "hybrid_fc_s0", np.load(FC / "hybrid_fc_s0/human_latents_timeline_filled.npy"))
w = w.merge(pp[["clip", "person", "clip_t0", "person_action_label"]], on=["clip", "person"]); w["avoid"] = w.person_action_label == 0; w["rel"] = (w.t_end_ns - w.clip_t0) / 1e9; w.to_csv(_SELF.parents[2] / "reports/timeline/hfc_compare_scores.csv", index=False)
M = ["Hybrid", "Hybrid + HST forecast"]; COL = {"Hybrid": "#444444", "Hybrid + HST forecast": "#d55e00"}; bins = np.arange(-6, 6.01, 0.5); thr = {m: np.quantile(w[~w.avoid][m], 0.9) for m in M}
print("n people", w.groupby(["clip", "person"]).ngroups, "avoid", w[w.avoid].groupby(["clip", "person"]).ngroups, "| window-level threshold (90th pct of not-avoid)", {k: round(v, 3) for k, v in thr.items()})
rows = []
for b0 in bins[:-1]:
    d = w[(w.rel >= b0) & (w.rel < b0 + 0.5)]; r = dict(t=b0 + 0.25)
    for m in M:
        per = d.groupby(["clip", "person", "avoid"])[m].mean().reset_index(); a_, n_ = per[per.avoid][m], per[~per.avoid][m]
        r[m + "|n_avoid"] = len(a_); r[m + "|mean_avoid"] = a_.mean(); r[m + "|mean_not"] = n_.mean(); r[m + "|auroc"] = roc_auc_score(per.avoid, per[m]) if len(a_) >= 5 and len(n_) >= 5 else np.nan
        pm = d.groupby(["clip", "person", "avoid"])[m].max().reset_index(); r[m + "|det"] = (pm[pm.avoid][m] > thr[m]).mean() if len(a_) >= 5 else np.nan; r[m + "|fa"] = (pm[~pm.avoid][m] > thr[m]).mean() if len(n_) >= 5 else np.nan
    rows.append(r)
T = pd.DataFrame(rows); T.to_csv(_SELF.parents[2] / "reports/timeline/hfc_compare_bins.csv", index=False)
f, ax = plt.subplots(1, 3, figsize=(17, 4.4))
for m in M:
    ax[0].plot(T.t, T[m + "|mean_avoid"], color=COL[m], lw=2, label=m + " · human-avoid"); ax[0].plot(T.t, T[m + "|mean_not"], color=COL[m], lw=1.4, ls="--", label=m + " · not avoid")
    ax[1].plot(T.t, T[m + "|auroc"], color=COL[m], lw=2, marker="o", ms=3, label=m); ax[2].plot(T.t, T[m + "|det"], color=COL[m], lw=2, marker="o", ms=3, label=m + " · avoid people flagged"); ax[2].plot(T.t, T[m + "|fa"], color=COL[m], lw=1.2, ls="--", label=m + " · not-avoid people flagged")
for a, t_, yl in zip(ax, ("mean P(avoid)", "AUROC, avoid vs not-avoid people (per person)", "share of people flagged (threshold = 90th pct of not-avoid windows)"), ("score", "AUROC", "share")):
    a.axvspan(0, 2.3, color="#999", alpha=.15, lw=0); a.set_xlabel("seconds since the labelled clip started"); a.set_ylabel(yl); a.set_title(t_, fontsize=10, loc="left"); a.spines[["top", "right"]].set_visible(False); a.legend(frameon=False, fontsize=7)
ax[1].axhline(.5, color="#999", lw=.8); f.tight_layout(); o = _SELF.parents[2] / "reports/timeline/hybrid_vs_forecast_over_time.png"; f.savefig(o, dpi=115); print(o)
pd.set_option("display.width", 250); print(T[["t"] + [m + s for m in M for s in ("|n_avoid", "|auroc", "|det", "|fa")]].round(2).to_string())
