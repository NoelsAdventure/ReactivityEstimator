"""F1 (avoid) by distance on the HEURISTIC rule-v3 + veto labels (3,672 people, 887 avoid; 5-fold recording-grouped CV, LR C=0.3 balanced, threshold 0.5),
from reports/compare_encoders_heuristic_v3veto.json. STARS = stars_release_m, Ours = Hybrid (hybrid_release_m), Ours + visual cues = Hybrid + 12 camera cue
features; encoder seeds 0-2 (line = mean, shaded = range; legend F1 = mean +- sd). Bins beyond 5 m have no avoiders and are omitted.
Output reports/f1_distance_ours.png. Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; python stage2/p2r/f1_distance_ours.py"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = json.load(open("reports/compare_encoders_heuristic_v3veto.json")); d["res"].update(json.load(open("reports/compare_encoders_heuristic_v3veto_mt.json"))["res"]); NB = 4; names = ["0–2", "2–3", "3–4", "4–5"]
M = {"MT": ("MT (pose)", "#9467bd", "D"), "STARS": ("STARS", "#1f77b4", "o"), "Ours": ("Hybrid", "#d62728", "s"), "Ours + visual cues": ("Hybrid + visual cues", "#2ca02c", "^")}
fig, ax = plt.subplots(figsize=(7.5, 5))
for lab, (key, c, mk) in M.items():
    A = np.array(d["res"][key]["bins_per_seed"])[:, :NB, 0]; o = np.array(d["res"][key]["overall"]["F1"]); sd = f" ± {o.std(ddof=1) * 100:.1f}" if len(o) > 1 else ""
    ax.plot(range(NB), A.mean(0) * 100, marker=mk, color=c, lw=2, ms=7, label=f"{lab}  (F1 = {o.mean() * 100:.1f}{sd}%)")
    ax.fill_between(range(NB), A.min(0) * 100, A.max(0) * 100, color=c, alpha=0.15, lw=0)
ax.set_xticks(range(NB)); ax.set_xticklabels(names); ax.set_xlabel("person–robot distance (m)"); ax.set_ylabel("F1 (avoid) %"); ax.set_ylim(60, 100)
ax.grid(alpha=.3); ax.legend(fontsize=8.5, loc="lower left")
ax.set_title("Person→robot avoid F1 by distance (heuristic rule-v3 + veto labels, 3,672 people)\n5-fold recording-grouped CV; encoder seeds 0–2 (shaded = range)\nMT = Multi-Transmotion, one run", fontsize=9.5)
plt.tight_layout(); plt.savefig("reports/f1_distance_ours.png", dpi=150); print("saved")
