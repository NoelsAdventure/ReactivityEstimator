"""Adaptive Conformal Inference (Gibbs & Candes 2021) on top of the avoid classifier, by person-robot distance.

Same people, labels, latents and grouped 5-fold CV as reports/f1_vs_distance_stars_hybrid.png
(MT behaviour windows matched to STARS train+dev nodes; STARS HEURISTIC labels; LR C=0.3 balanced).
Out-of-fold P(avoid) is replayed online in time order (recording, then window start) through
label-conditional (Mondrian) ACI: one alpha_t and one score history per true class, so the minority
avoid class gets its own coverage guarantee.
  score for class k  s_k = 1 - P(k)
  include k at time t iff s_k <= q_k(t) = Quantile_{1-alpha_k(t)}(past class-k scores)
  after y_t = k is revealed: alpha_k <- alpha_k + gamma * (alpha - err_t)
In P(avoid) terms: avoid is in the set iff P >= 1 - q_avoid, not-avoid iff P <= q_not, so the
"uncertainty margin" is the band [1 - q_avoid, q_not]; a person inside it gets the set {avoid, not}.
Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; python stage2/aci/aci_distance.py
"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, "src")
from scand_hst.mt import classify_table as ct
from scand_hst.mt.build_windows_vit import OUT_DEFAULT
from scand_hst.mt.classify_behaviour import robot_feats
sys.path.insert(0, str(ct.ROOT / "stage2"))
from common import OUT, load_store, split_indices, target_nodes
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

import os
MODE = os.environ.get("ACI_MODE", "class")   # "class" = per true class; "dist" = per (true class, distance group)
ALPHA, GAMMA = 0.10, 0.005
BURN = 30 if MODE == "class" else 10
SUF = "" if MODE == "class" else "_distcond"

z = np.load(OUT_DEFAULT / "behaviour_windows.npz"); meta = pd.read_parquet(OUT_DEFAULT / "behaviour_meta.parquet")
B = np.load(OUT_DEFAULT / "ft_eval" / "behaviour_latents.npz")
st = load_store(); sp = split_indices(st); er, sl = [], []
for k in ("train", "dev"):
    r, p, _ = target_nodes(st, sp[k]); er += list(r); sl += list(p)
key = {(st["episode"][r], int(st["person_id"][r, p])): i for i, (r, p) in enumerate(zip(er, sl))}
mi = np.array([key.get((e, int(p)), -1) for e, p in zip(meta.episode, meta.person)]); ok = mi >= 0
yr, yp, g = B["yr"][ok], B["yp"][ok], z["rec"][ok]
t0 = z["t0_ns"][ok]
lat = {r: np.vstack([np.load(OUT / r / "latents.npz")[s] for s in ("train", "dev")])[mi[ok]] for r in ("stars_release_m_s0", "hybrid_release_m_s0")}
X = {"STARS": lat["stars_release_m_s0"], "Hybrid": lat["hybrid_release_m_s0"]}
d = robot_feats(z["target"], z["rec"], z["t0_ns"])[:, 0][ok]
edges = np.array([0, 2, 3, 4, 5, 6, 8, 25]); b = np.digitize(d, edges) - 1
names = [f"{edges[i]:g}–{edges[i+1]:g}" for i in range(6)] + ["8+"]
order = np.lexsort((t0, g))
DG = np.digitize(d, [3, 4, 5]) if MODE == "dist" else np.zeros(len(d), int)   # groups 0-3, 3-4, 4-5, 5+ m
GNAMES = ["0\u20133 m", "3\u20134 m", "4\u20135 m", "5+ m"]


def aci(P, y):
    """P = P(avoid), y = 1 avoid. Returns per-step lo, hi (band on P), set membership, after-burn mask."""
    n = len(P); lo = np.zeros(n); hi = np.ones(n); inA = np.ones(n, bool); inN = np.ones(n, bool); warm = np.zeros(n, bool)
    a = {(k, gg): ALPHA for k in (0, 1) for gg in range(4)}; hist = {kk: [] for kk in a}; trace = []
    for t in order:
        q = {}; G = int(DG[t])
        for k in (0, 1):
            h = hist[(k, G)]; ak = a[(k, G)]
            if len(h) < BURN or ak <= 0: q[k] = np.inf          # not calibrated yet -> class stays in the set
            elif ak >= 1: q[k] = -np.inf
            else: q[k] = np.quantile(h, min(1.0, np.ceil((len(h) + 1) * (1 - ak)) / len(h)), method="higher")
        warm[t] = True if MODE == "dist" else (len(hist[(0, 0)]) >= BURN and len(hist[(1, 0)]) >= BURN)
        lo[t] = 1 - q[1]; hi[t] = q[0]                       # avoid in set iff P>=lo ; not in set iff P<=hi
        inA[t] = (1 - P[t]) <= q[1]; inN[t] = P[t] <= q[0]
        k = int(y[t]); err = float(not (inA[t] if k else inN[t]))
        a[(k, G)] += GAMMA * (ALPHA - err); hist[(k, G)].append(1 - (P[t] if k else 1 - P[t]))
        trace.append((a[(1, G)], a[(0, G)]))
    return lo, hi, inA, inN, warm, np.array(trace)


res = {}; fig, ax = plt.subplots(3, 2, figsize=(12, 9.5), gridspec_kw={"height_ratios": [3, 1.6, 1]}, sharex=True)
col = {"avoid": "#d62728", "not avoid": "#1f77b4"}
for j, (dn, yy) in enumerate((("Robot→person", yr == 0), ("Person→robot", yp == 0))):
    y = yy.astype(int); res[dn] = {}
    for mname, ls, off in (("Hybrid", "-", 0.08), ("STARS", "--", -0.08)):
        _, P = ct.cv(X[mname], y, g, True)
        lo, hi, inA, inN, warm, tr = aci(P, y)
        both = inA & inN; cov = np.where(y == 1, inA, inN); w = warm
        if MODE == "dist":
            print("  per group coverage avoid/not, unsure share:", [(GNAMES[q_], round(float(cov[(DG == q_) & (y == 1)].mean()), 2) if ((DG == q_) & (y == 1)).any() else None, round(float(cov[(DG == q_) & (y == 0)].mean()), 2), round(float(both[DG == q_].mean()), 2)) for q_ in range(4)])
        R = {"coverage_avoid": float(cov[w & (y == 1)].mean()), "coverage_not": float(cov[w & (y == 0)].mean()),
             "final_alpha_avoid": float(tr[-1, 0]), "final_alpha_not": float(tr[-1, 1]), "bins": []}
        for cls, m, c in (("avoid", y == 1, col["avoid"]), ("not avoid", y == 0, col["not avoid"])):
            med, q1, q3, amb, cv_ = [], [], [], [], []
            for i in range(7):
                s = w & m & (b == i)
                if s.sum() < 3: med.append(np.nan); q1.append(np.nan); q3.append(np.nan); amb.append(np.nan); cv_.append(np.nan); continue
                pp = P[s]; med.append(np.median(pp)); q1.append(np.percentile(pp, 25)); q3.append(np.percentile(pp, 75))
                amb.append(both[s].mean()); cv_.append(cov[s].mean())
            xs = np.arange(7) + off * (1 if cls == "avoid" else -1) * 0.5 + (0.0 if mname == "Hybrid" else 0.0)
            if mname == "Hybrid":
                ax[0, j].errorbar(np.arange(7) + (0.1 if cls == "avoid" else -0.1), med, yerr=[np.array(med) - q1, np.array(q3) - med], fmt="o", color=c, capsize=3, label=f"{cls}: median P(avoid), IQR")
            ax[1, j].plot(range(7), amb, marker="o", color=c, ls=ls, label=f"{mname}, {cls}")
            R["bins"].append({"model": mname, "class": cls, "median_P": med, "ambiguous": amb, "coverage": cv_})
        if mname == "Hybrid":
            blo = [np.clip(np.mean(np.clip(lo[w & (b == i)], 0, 1)), 0, 1) if (w & (b == i)).sum() else np.nan for i in range(7)]
            bhi = [np.clip(np.mean(np.clip(hi[w & (b == i)], 0, 1)), 0, 1) if (w & (b == i)).sum() else np.nan for i in range(7)]
            ax[0, j].fill_between(range(7), blo, bhi, color="#999", alpha=0.3, step=None, label="ACI uncertainty band (both labels in set)")
            ax[0, j].plot(range(7), blo, color="#d62728", lw=0.8, ls=":"); ax[0, j].plot(range(7), bhi, color="#1f77b4", lw=0.8, ls=":")
            R["band_lo"] = blo; R["band_hi"] = bhi
        res[dn][mname] = R
        print(dn, mname, {k: round(v, 3) for k, v in R.items() if isinstance(v, float)})
    npos = [int(((b == i) & (y == 1)).sum()) for i in range(7)]; nn = [int((b == i).sum()) for i in range(7)]
    ax[2, j].bar(range(7), nn, color="#ccc"); ax[2, j].bar(range(7), npos, color="#d62728")
    for i in range(7): ax[2, j].text(i, nn[i], f"{npos[i]}/{nn[i]}", ha="center", va="bottom", fontsize=8)
    ax[0, j].set_title(f"{dn}\n(Hybrid; ACI α={ALPHA}, γ={GAMMA}, " + ("label-conditional)" if MODE == "class" else "label x distance conditional)"), fontsize=11)
    ax[0, j].set_ylim(-0.02, 1.02); ax[0, j].grid(alpha=.3); ax[1, j].grid(alpha=.3); ax[1, j].set_ylim(-0.02, 1.02)
    ax[2, j].set_xticks(range(7)); ax[2, j].set_xticklabels(names); ax[2, j].set_xlabel("person–robot distance at last observed frame (m)")
    ax[2, j].set_yscale("log")
ax[0, 0].set_ylabel("P(avoid)"); ax[1, 0].set_ylabel("share with set\n{avoid, not} (unsure)"); ax[2, 0].set_ylabel("people (red = avoid)")
ax[0, 0].legend(fontsize=8, loc="upper right"); ax[1, 0].legend(fontsize=7, ncol=2)
fig.suptitle("Uncertainty by distance: STARS heuristic labels, 3,672 people (MT windows matched to STARS train+dev)\ngrouped 5-fold CV (out-of-fold P), 90% target coverage per class" + ("" if MODE == "class" else " AND distance group (0-3, 3-4, 4-5, 5+ m); a class with <10 past examples in a group stays in the set"), fontsize=10)
plt.tight_layout(); plt.savefig(f"reports/aci_vs_distance{SUF}.png", dpi=130)
json.dump(res, open(f"reports/aci_vs_distance{SUF}.json", "w"), indent=1, default=float)
print("n", len(y), "bins n", nn)
