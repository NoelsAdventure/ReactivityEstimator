"""Plot HST ADE@3s vs person-robot distance, avoid vs not-avoid people (person->robot heuristic = rule-v2 on the first 10 rows, the label used everywhere for STARS p2r).
Input: reports/hst_ade_distance_rows.npy from hst_ade_distance.py (episode, slot, dist, ade_ml, fde_ml, ade_best, fde_best, ade_cv, fde_cv, ade2s_ml).
Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; PYTHONPATH=src:stage2 python stage2/aci/hst_ade_plot.py"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(_SELF.parents[1]))
from common import load_store
from p2r_data import rule_v2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R0 = _SELF.parents[3] / "reports"
RA = np.load(R0 / "hst_ade_distance_rows.npy"); ep, sl = RA[:, 0].astype(int), RA[:, 1].astype(int); d = RA[:, 2]
st = load_store(); rule = rule_v2(st["robot"][:, None, :10, :2], st["pos"][:, :, :10, :2]) & st["person_valid"]; y = rule[ep, sl].astype(int)
edges = np.array([0, 2, 3, 4, 5, 6, 8, 100]); b = np.digitize(d, edges) - 1; names = [f"{edges[i]:g}–{edges[i+1]:g}" for i in range(6)] + ["8+"]
cols = {"HST (most likely mode, used in forecast store)": (3, "-", "o"), "HST best of 6 modes (oracle pick)": (5, "--", "s"), "constant velocity": (7, ":", "^")}
fig, ax = plt.subplots(2, 1, figsize=(8, 7), gridspec_kw={"height_ratios": [3, 1]}, sharex=True); out = {}
for cls, c, off in ((1, "#d62728", 0.08), (0, "#1f77b4", -0.08)):
    lab = "avoid" if cls else "not avoid"
    for n, (k, ls, mk) in cols.items():
        m_, lo, hi = [], [], []
        for i in range(7):
            v = RA[(b == i) & (y == cls), k]
            if len(v) < 5: m_.append(np.nan); lo.append(np.nan); hi.append(np.nan); continue
            bs = [np.random.default_rng(j).choice(v, len(v)).mean() for j in range(300)]; m_.append(v.mean()); lo.append(np.percentile(bs, 2.5)); hi.append(np.percentile(bs, 97.5))
        m_ = np.array(m_); x = np.arange(7) + off
        ax[0].errorbar(x, m_, yerr=[m_ - lo, np.array(hi) - m_], color=c, ls=ls, marker=mk, ms=5, capsize=2, label=f"{lab}: {n}")
        out[f"{lab} | {n}"] = m_.tolist()
        print(f"{lab:9s} {n:48s}", np.round(m_, 2))
npos = [int(((b == i) & (y == 1)).sum()) for i in range(7)]; nn = [int((b == i).sum()) for i in range(7)]
ax[1].bar(range(7), nn, color="#ccc"); ax[1].bar(range(7), npos, color="#d62728")
for i in range(7): ax[1].text(i, nn[i], f"{npos[i]}/{nn[i]}", ha="center", va="bottom", fontsize=8)
ax[0].set_title("Forecast error by distance: avoid vs not-avoid people (person→robot heuristic = rule-v2)\nzero-shot HST (JRDB) vs constant velocity; history 0–2 s, scored +1/3..+3 s; STARS store, 12,992 people\nmean ADE, bars = bootstrap 95% CI; bins with < 5 people omitted", fontsize=9.5)
ax[0].set_ylabel("ADE over 3 s (m)"); ax[0].grid(alpha=.3); ax[0].legend(fontsize=7, ncol=2); ax[0].set_ylim(0, None)
ax[1].set_ylabel("people\n(red = avoid)"); ax[1].set_ylim(0, max(nn) * 1.18); ax[1].set_xticks(range(7)); ax[1].set_xticklabels(names)
ax[1].set_xlabel("person–robot distance at last observed frame (m)")
plt.tight_layout(); plt.savefig(R0 / "hst_ade_vs_distance_avoid.png", dpi=130)
json.dump({"avoid_per_bin": npos, "n_per_bin": nn, "mean_ade3s": out}, open(R0 / "hst_ade_vs_distance_avoid.json", "w"), indent=1)
