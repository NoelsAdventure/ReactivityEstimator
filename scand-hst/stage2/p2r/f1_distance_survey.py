"""Person->robot F1 (avoid) vs person-robot distance at the last frame of the labelled clip, on the 399 SocialNav-SUB SURVEY people (human labels).
Machinery from p2r_improve.py (exec'd head): 5 recording-grouped folds, thresholds (and C) chosen on training recordings only.
Scorers: rule-v2; P3 = probe trained on rule-v2 heuristic labels (3 encoder x 3 head seeds), threshold from training recordings;
survey-label LR on the frozen latents (3 encoder seeds averaged, class_weight balanced). STARS and Hybrid.
Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; PYTHONPATH=src:stage2 python stage2/p2r/f1_distance_survey.py
"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import json
from pathlib import Path
src = (_SELF.parents[1] / "p2r_improve.py").read_text(); head = src[: src.index("res = {}")]
ns = {"__file__": str(_SELF.parents[1] / "p2r_improve.py")}; exec(compile(head, "p2r_improve_head", "exec"), ns); globals().update({k: v for k, v in ns.items() if k != "__file__"})
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ee, ss = meta.episode.values, meta.slot.values
d = np.linalg.norm(z["pos"][ee, ss, -1, :2] - z["robot"][ee, -1, :2], axis=1)
print("distance at last frame: median", np.median(d), "range", d.min(), d.max())
edges = np.array([0, 2, 3, 4, 5, 6, 8, 100]); b = np.digitize(d, edges) - 1
names = [f"{edges[i]:g}–{edges[i+1]:g}" for i in range(6)] + ["8+"]
runs = {"rule-v2 (geometry rule)": run_fixed(rule)}
for nm in ("STARS", "Hybrid"):
    k = "hybrid" if nm == "Hybrid" else "STARS"
    runs[f"{nm} P3 (heuristic-trained probe)"] = run_fixed(Pn[k])
    runs[f"{nm} survey-label LR"] = run_lr(LAT[k])
sty = {"rule-v2 (geometry rule)": ("#555", ":"), "STARS P3 (heuristic-trained probe)": ("#1f77b4", "-"), "STARS survey-label LR": ("#1f77b4", "--"),
       "Hybrid P3 (heuristic-trained probe)": ("#d62728", "-"), "Hybrid survey-label LR": ("#d62728", "--")}
fig, ax = plt.subplots(2, 1, figsize=(7.5, 6.8), gridspec_kw={"height_ratios": [3, 1]}, sharex=True); res = {}
for n, (sc, pr) in runs.items():
    fb = [f1(y[b == i], pr[b == i]) if y[b == i].sum() > 0 else np.nan for i in range(7)]
    res[n] = {"F1_all": float(f1(y, pr)), "bins": fb}; print(f"{n:40s} all {f1(y, pr):.3f}", np.round(fb, 2))
    ax[0].plot(range(7), fb, marker="o", color=sty[n][0], ls=sty[n][1], label=f"{n} (all: {f1(y, pr):.2f})")
npos = [int(((b == i) & (y == 1)).sum()) for i in range(7)]; nn = [int((b == i).sum()) for i in range(7)]; print("avoid/n per bin", list(zip(npos, nn)))
ax[1].bar(range(7), nn, color="#ccc"); ax[1].bar(range(7), npos, color="#d62728")
for i in range(7):
    ax[1].text(i, nn[i], f"{npos[i]}/{nn[i]}", ha="center", va="bottom", fontsize=8)
    if npos[i] == 0: ax[0].text(i, 0.03, "no avoid\nlabels", ha="center", fontsize=7, color="#666")
ax[0].set_title(f"Person→robot avoid: F1 by distance, SURVEY labels\n{len(y)} SocialNav-SUB people ({int(y.sum())} avoid), 5-fold recording-grouped CV\nthresholds and C chosen on training recordings only", fontsize=10)
ax[0].set_ylabel("F1 (avoid)"); ax[0].set_ylim(-0.02, 1.0); ax[0].grid(alpha=.3); ax[0].legend(fontsize=7.5)
ax[1].set_ylabel("people\n(red = avoid)"); ax[1].set_ylim(0, max(nn) * 1.18); ax[1].set_xticks(range(7)); ax[1].set_xticklabels(names)
ax[1].set_xlabel("person–robot distance at last frame of the labelled clip (m)")
plt.tight_layout(); plt.savefig(OUT.parent.parent.parent.parent / "scand-hst/reports/f1_vs_distance_p2r_survey.png", dpi=130)
json.dump({"n": int(len(y)), "avoid_per_bin": npos, "n_per_bin": nn, "res": res}, open(OUT.parent.parent.parent.parent / "scand-hst/reports/f1_vs_distance_p2r_survey.json", "w"), indent=1, default=float)
