"""Person->robot F1 (avoid) vs person-robot distance at last observed frame: STARS, STARS + HST forecast, Hybrid, Hybrid + HST forecast.
Same people / labels / classifier as reports/f1_vs_distance_stars_hybrid.png: 3,672 MT camera windows matched to STARS train+dev nodes,
STARS HEURISTIC person->robot labels (avoid vs rest), frozen seed-0 latents, standardised LR C=0.3 balanced, recording-grouped 5-fold CV.
Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; python stage2/p2r/f1_distance_fc.py
"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import sys, json
import numpy as np, pandas as pd
sys.path.insert(0, "src")
from sklearn.metrics import f1_score
from scand_hst.mt import classify_table as ct
from scand_hst.mt.build_windows_vit import OUT_DEFAULT
from scand_hst.mt.classify_behaviour import robot_feats
sys.path.insert(0, str(ct.ROOT / "stage2"))
from common import OUT, load_store, split_indices, target_nodes
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

z = np.load(OUT_DEFAULT / "behaviour_windows.npz"); meta = pd.read_parquet(OUT_DEFAULT / "behaviour_meta.parquet")
B = np.load(OUT_DEFAULT / "ft_eval" / "behaviour_latents.npz")
st = load_store(); sp = split_indices(st); er, sl = [], []
for k in ("train", "dev"):
    r, p, _ = target_nodes(st, sp[k]); er += list(r); sl += list(p)
key = {(st["episode"][r], int(st["person_id"][r, p])): i for i, (r, p) in enumerate(zip(er, sl))}
mi = np.array([key.get((e, int(p)), -1) for e, p in zip(meta.episode, meta.person)]); ok = mi >= 0
y = (B["yp"][ok] == 0).astype(int); g = z["rec"][ok]
FC = OUT.parent.parent / "v1_stage2_fc/stage2a"
ld = lambda d, r: np.vstack([np.load(d / r / "latents.npz")[s] for s in ("train", "dev")])[mi[ok]]
X = {"STARS": ld(OUT, "stars_release_m_s0"), "STARS + HST forecast": ld(FC, "stars_fc_s0"),
     "Hybrid": ld(OUT, "hybrid_release_m_s0"), "Hybrid + HST forecast": ld(FC, "hybrid_fc_s0")}
sty = {"STARS": ("#1f77b4", "-"), "STARS + HST forecast": ("#1f77b4", "--"), "Hybrid": ("#d62728", "-"), "Hybrid + HST forecast": ("#d62728", "--")}
d = robot_feats(z["target"], z["rec"], z["t0_ns"])[:, 0][ok]
edges = np.array([0, 2, 3, 4, 5, 6, 8, 25]); b = np.digitize(d, edges) - 1
names = [f"{edges[i]:g}–{edges[i+1]:g}" for i in range(6)] + ["8+"]

fig, ax = plt.subplots(2, 1, figsize=(7.5, 6.5), gridspec_kw={"height_ratios": [3, 1]}, sharex=True); res = {}
for n, x in X.items():
    pr, _ = ct.cv(x, y, g, True)
    f = [f1_score(y[b == i], pr[b == i], zero_division=0) if y[b == i].sum() > 0 else np.nan for i in range(7)]
    res[n] = {"overall": float(f1_score(y, pr)), "bins": f}; print(n, round(res[n]["overall"], 3), np.round(f, 2))
    ax[0].plot(range(7), f, marker="o", color=sty[n][0], ls=sty[n][1], label=f"{n} (all: {res[n]['overall']:.2f})")
npos = [int(((b == i) & (y == 1)).sum()) for i in range(7)]; nn = [int((b == i).sum()) for i in range(7)]
ax[1].bar(range(7), nn, color="#ccc"); ax[1].bar(range(7), npos, color="#d62728")
for i in range(7):
    ax[1].text(i, nn[i], f"{npos[i]}/{nn[i]}", ha="center", va="bottom", fontsize=8)
    if npos[i] == 0: ax[0].text(i, 0.03, "no avoid\nlabels", ha="center", fontsize=7, color="#666")
ax[0].set_title("Person→robot avoid: F1 by distance\nSTARS heuristic labels, 3,672 people, grouped 5-fold CV, LR C=0.3 balanced", fontsize=10)
ax[0].set_ylabel("F1 (avoid)"); ax[0].set_ylim(-0.02, 1.0); ax[0].grid(alpha=.3); ax[0].legend(fontsize=8)
ax[1].set_ylabel("people\n(red = avoid)"); ax[1].set_ylim(0, max(nn) * 1.15); ax[1].set_xticks(range(7)); ax[1].set_xticklabels(names)
ax[1].set_xlabel("person–robot distance at last observed frame (m)")
plt.tight_layout(); plt.savefig("reports/f1_vs_distance_p2r_forecast.png", dpi=130)
json.dump({"n": int(ok.sum()), "avoid_per_bin": npos, "n_per_bin": nn, "res": res}, open("reports/f1_vs_distance_p2r_forecast.json", "w"), indent=1, default=float)
