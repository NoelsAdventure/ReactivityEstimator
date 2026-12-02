"""HST most-likely-mode ADE over 3 s vs person-robot distance, avoid vs not avoid. Two figures:
 heuristic: STARS store, 12,992 people, label = rule-v2 (person->robot heuristic), rows from hst_ade_distance.py (history 0-2 s, distance at 2 s)
 survey:    survey cohort people with a long camera track (survey_ade_prep.py + survey_ade_hst.py), label = human survey label
Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; PYTHONPATH=src:stage2 python stage2/aci/ade_ml_plots.py"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(_SELF.parents[1]))
from common import load_store
from p2r_data import rule_v2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R0 = _SELF.parents[3] / "reports"; TL = Path("/home/nail/Noel/social-nav/datasets/scand_stars_aligned/v1_stage2/timeline")
edges = np.array([0, 2, 3, 4, 5, 6, 8, 100]); names = [f"{edges[i]:g}–{edges[i+1]:g}" for i in range(6)] + ["8+"]
def fig(d, ade, y, title, out, minn):
    b = np.digitize(d, edges) - 1
    f, ax = plt.subplots(2, 1, figsize=(8, 6.6), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    for cls, c, off, lab in ((1, "#d62728", 0.06, "avoid"), (0, "#1f77b4", -0.06, "not avoid")):
        m_, lo, hi = [], [], []
        for i in range(7):
            v = ade[(b == i) & (y == cls)]
            if len(v) < minn: m_.append(np.nan); lo.append(np.nan); hi.append(np.nan); continue
            bs = [np.random.default_rng(j).choice(v, len(v)).mean() for j in range(500)]; m_.append(v.mean()); lo.append(np.percentile(bs, 2.5)); hi.append(np.percentile(bs, 97.5))
        m_ = np.array(m_); ax[0].errorbar(np.arange(7) + off, m_, yerr=[m_ - lo, np.array(hi) - m_], color=c, marker="o", capsize=3, label=f"{lab} (all: {ade[y == cls].mean():.2f} m, n={int((y == cls).sum())})")
        print(out, lab, np.round(m_, 2))
    npos = [int(((b == i) & (y == 1)).sum()) for i in range(7)]; nn = [int((b == i).sum()) for i in range(7)]
    ax[1].bar(range(7), nn, color="#ccc"); ax[1].bar(range(7), npos, color="#d62728")
    for i in range(7): ax[1].text(i, nn[i], f"{npos[i]}/{nn[i]}", ha="center", va="bottom", fontsize=8)
    ax[0].set_title(title, fontsize=9.5); ax[0].set_ylabel("ADE over 3 s (m), HST most likely mode"); ax[0].grid(alpha=.3); ax[0].legend(fontsize=8); ax[0].set_ylim(0, None)
    ax[1].set_ylabel("people\n(red = avoid)"); ax[1].set_ylim(0, max(nn) * 1.2); ax[1].set_xticks(range(7)); ax[1].set_xticklabels(names); ax[1].set_xlabel("person–robot distance at forecast start (last observed frame) (m)")
    plt.tight_layout(); plt.savefig(R0 / out, dpi=130); plt.close()
RA = np.load(R0 / "hst_ade_distance_rows.npy"); ep, sl = RA[:, 0].astype(int), RA[:, 1].astype(int)
st = load_store(); rule = rule_v2(st["robot"][:, None, :10, :2], st["pos"][:, :, :10, :2]) & st["person_valid"]
fig(RA[:, 2], RA[:, 3], rule[ep, sl].astype(int), "HST forecast error by distance, HEURISTIC labels (rule-v2 person→robot)\nzero-shot HST (JRDB), most likely mode; history 0–2 s, scored +1/3..+3 s; STARS tracks, 12,992 people\nmean, bars = bootstrap 95% CI; bins with < 5 people omitted", "hst_ade_ml_heuristic.png", 5)
m = pd.read_csv(TL / "survey_ade_windows.csv")
fig(m.dist.values, m.ade_ml.values, m.y.values, f"HST forecast error by distance, SURVEY labels\nzero-shot HST (JRDB), most likely mode; 2 s history, scored +1/3..+3 s; camera (HMR2) tracks\n{len(m)} survey people with \u2265 5 s of track; window nearest the labelled clip (median {m.tc_minus_clip_end.abs().median():.1f} s away); bars = bootstrap 95% CI; bins with < 2 people omitted", "hst_ade_ml_survey.png", 2)
