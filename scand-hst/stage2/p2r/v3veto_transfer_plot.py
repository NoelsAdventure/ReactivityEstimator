"""Figure for reports/v3veto_transfer_survey.json: classifiers trained on HEURISTIC labels (rule-v2 or rule-v3 + veto) of the 3,672 camera-matched people,
scored on the 399 SURVEY people (64 avoid). Bars = mean over encoder seeds 0-2, whiskers = min/max seed. Output reports/v3veto_transfer_survey.png.
Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; python stage2/p2r/v3veto_transfer_plot.py"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

d = json.load(open("reports/v3veto_transfer_survey.json")); R = d["results"]
MODELS = ["STARS", "STARS + visual cues", "Hybrid", "Hybrid + visual cues"]
LABS = [("rule-v2", f"trained on rule-v2 ({d['train_avoid_v2']} of {d['train_people']} avoid)", "#9aa4b1"),
        ("rule-v3 + veto", f"trained on rule-v3 + veto ({d['train_avoid_v3veto']} of {d['train_people']} avoid)", "#2ca02c")]
PANELS = [("AUROC", "survey AUROC", 0.5, "chance 0.5"), ("AP", "survey average precision", 64 / 399, "base rate 0.16"),
          ("F1@cv", "survey F1, threshold from survey training folds", None, None), ("F1@cv+veto", "same, after the veto", None, None),
          ("called@0.5", "people called avoid at p >= 0.5 (of 399)", 64, "true avoiders 64")]
fig, axs = plt.subplots(1, len(PANELS), figsize=(22, 5.2))
x = np.arange(len(MODELS)); W = 0.38
for ax, (k, title, ref, reftxt) in zip(axs, PANELS):
    for j, (lab, leg, c) in enumerate(LABS):
        v = [np.array(R[f"{m} | trained on {lab}"][k], float) for m in MODELS]; mu = np.array([a.mean() for a in v])
        err = np.array([[a.mean() - a.min() for a in v], [a.max() - a.mean() for a in v]])
        ax.bar(x + (j - 0.5) * W, mu, W, color=c, yerr=err, capsize=3, label=leg)
        for xi, m_, top in zip(x + (j - 0.5) * W, mu, [a.max() for a in v]): ax.text(xi, top + (0.01 if k != "called@0.5" else 4), f"{m_:.2f}" if k != "called@0.5" else f"{m_:.0f}", ha="center", va="bottom", fontsize=8)
    if ref is not None: ax.axhline(ref, color="k", ls="--", lw=1); ax.text(len(MODELS) - 0.5, ref, reftxt, ha="right", va="bottom", fontsize=8)
    if k.startswith("F1"):
        ax.axhline(0.576, color="#d62728", ls=":", lw=1.5, label="rule-v3 + veto applied directly: 0.576")
        ax.axhline(0.48, color="#1f77b4", ls=":", lw=1.5, label="best survey-trained LR (STARS + cues): 0.48")
        ax.legend(handles=ax.get_lines()[-2:], fontsize=7.5, loc="upper left")
    ax.set_xticks(x); ax.set_xticklabels([m.replace(" + visual cues", "\n+ visual cues") for m in MODELS], fontsize=9)
    ax.set_title(title, fontsize=10); ax.grid(axis="y", alpha=.3)
    ax.set_ylim(0, 1.0 if k in ("AUROC",) else (0.85 if k != "called@0.5" else 420))
axs[0].legend(fontsize=8, loc="lower left")
fig.suptitle("Trained on heuristic labels (3,672 camera-matched people, no survey label used), scored on SURVEY labels (399 people, 64 avoid)\n"
             "standardised LR (C=0.3, balanced) on frozen latent [+ 12 camera cue features]; bars = mean of encoder seeds 0-2, whiskers = min/max seed", fontsize=10.5)
plt.tight_layout(rect=(0, 0, 1, 0.93)); plt.savefig("reports/v3veto_transfer_survey.png", dpi=110); print("saved")
