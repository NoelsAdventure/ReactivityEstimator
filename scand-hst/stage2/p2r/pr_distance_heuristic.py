"""Does the classifier lean toward 'avoid' or 'not avoid'? Precision, recall and predicted vs true avoid share by distance (HEURISTIC rule-v2 labels).
Same people / classifier as f1_distance_heuristic_variants.py SEEDS3=1: 3,672 MT-matched people, LR C=0.3 balanced, 5-fold recording-grouped CV,
threshold 0.5; STARS (stars_release_m_s0-2), STARS + forecast (aci_none_obs_s0-2), STARS + weighted forecast (aci_norm_h_f1_obs_s0-2); mean over seeds.
Output reports/pr_vs_distance_heuristic.{png,json}. Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; python stage2/p2r/pr_distance_heuristic.py"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import sys, json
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
d = robot_feats(z["target"], z["rec"], z["t0_ns"])[:, 0][ok]; edges = np.array([0, 2, 3, 4, 5, 6, 8, 25]); b = np.digitize(d, edges) - 1; NB = 7
names = [f"{edges[i]:g}–{edges[i+1]:g}" for i in range(6)] + ["8+"]
FC = OUT.parent.parent / "v1_stage2_fc/stage2a"; ld = lambda dd, r: np.vstack([np.load(dd / r / "latents.npz")[s] for s in ("train", "dev")])[mi[ok]]
import os
HY = os.environ.get("ENC", "stars") == "hybrid"; NM = (lambda n: n.replace("STARS", "Hybrid")) if HY else (lambda n: n)
_b, _f, _w = ("hybrid_release_m", "hybrid_none_obs", "hybrid_norm_h_f1_obs") if HY else ("stars_release_m", "aci_none_obs", "aci_norm_h_f1_obs")
PARTIAL = os.environ.get("PARTIAL") == "1"   # Hybrid before the leak-closed runs exist: forecast = hybrid_fc_s0 (seed 0, original), + visual cues, no weighted line
SSb = [ld(OUT, f"{_b}_s{k}") for k in range(3)]
if PARTIAL:
    CUE = ct.camera_feats(meta, z)[ok]
    X = {"STARS": SSb, "STARS + HST forecast": [ld(FC, "hybrid_fc_s0")], "STARS + visual cues": [np.hstack([x_, CUE]) for x_ in SSb]}
else:
    X = {"STARS": SSb, "STARS + HST forecast": [ld(FC, f"{_f}_s{k}") for k in range(3)], "STARS + weighted forecast": [ld(FC, f"{_w}_s{k}") for k in range(3)]}
sty = {"STARS": ("#1f77b4", "-", "o"), "STARS + HST forecast": ("#ff7f0e", "--", "s"), "STARS + weighted forecast": ("#9467bd", "-", "D"), "STARS + visual cues": ("#2ca02c", "-.", "^")}
def stats(pr, m):
    tp = ((pr == 1) & (y == 1) & m).sum(); fp = ((pr == 1) & (y == 0) & m).sum(); fn = ((pr == 0) & (y == 1) & m).sum()
    return (tp / (tp + fp) if tp + fp else np.nan), (tp / (tp + fn) if tp + fn else np.nan), (pr[m] == 1).mean() if m.any() else np.nan
res = {}; fig, ax = plt.subplots(4, 1, figsize=(7.8, 11), sharex=True, gridspec_kw={"height_ratios": [2, 2, 2, 1]})
for n, xs in X.items():
    P = [ct.cv(x, y, g, True)[0] for x in xs]
    A = np.array([[stats(pr, b == i) for i in range(NB)] for pr in P])   # seeds x bins x (prec, rec, pred share)
    O = np.array([stats(pr, np.ones(len(y), bool)) for pr in P])
    res[n] = {"overall_precision": O[:, 0].tolist(), "overall_recall": O[:, 1].tolist(), "overall_pred_share": O[:, 2].tolist(), "bins_mean": np.nanmean(A, 0).tolist()}
    print(f"{NM(n):28s} precision {O[:, 0].mean():.3f}  recall {O[:, 1].mean():.3f}  called avoid {O[:, 2].mean():.3f} (true {y.mean():.3f})")
    for r_, (lab, j) in enumerate((("precision", 0), ("recall", 1), ("pred share", 2))):
        mu = np.nanmean(A[:, :, j], 0); ax[r_].plot(range(NB), mu, marker=sty[n][2], color=sty[n][0], ls=sty[n][1], ms=6,
                                                       label=f"{NM(n)}  overall {O[:, j].mean():.2f}"); ax[r_].fill_between(range(NB), np.nanmin(A[:, :, j], 0), np.nanmax(A[:, :, j], 0), color=sty[n][0], alpha=0.12, lw=0)
tr = np.array([y[b == i].mean() for i in range(NB)]); ax[2].plot(range(NB), tr, color="#d62728", lw=2.5, marker="*", ms=10, label=f"TRUE avoid share  overall {y.mean():.2f}")
npos = [int(((b == i) & (y == 1)).sum()) for i in range(NB)]; nn = [int((b == i).sum()) for i in range(NB)]
ax[0].set_ylabel("precision (avoid)\nof people called avoid,\nshare truly avoid"); ax[1].set_ylabel("recall (avoid)\nof true avoiders,\nshare caught"); ax[2].set_ylabel("share of people\ncalled avoid")
for a in ax[:3]: a.set_ylim(-0.02, 1.02); a.grid(alpha=.3); a.legend(fontsize=7.5, loc="upper right")
ax[3].bar(range(NB), nn, color="#ccc"); ax[3].bar(range(NB), npos, color="#d62728")
for i in range(NB): ax[3].text(i, nn[i], f"{npos[i]}/{nn[i]}", ha="center", va="bottom", fontsize=8)
ax[3].set_ylim(0, max(nn) * 1.18); ax[3].set_ylabel("people\n(red = avoid)"); ax[3].set_xticks(range(NB)); ax[3].set_xticklabels(names); ax[3].set_xlabel("person–robot distance at last observed frame (m)")
ax[0].set_title("Does the classifier lean toward avoid? HEURISTIC labels (rule-v2; 3,672 people, 490 avoid)\nLR (C=0.3, balanced), 5-fold recording-grouped CV, threshold 0.5\nencoder seeds 0–2 (line = mean, shaded = range)" + ("; forecast model: seed 0 only" if PARTIAL else "") + "\npredicted share above the red TRUE line = over-calls avoid; below = under-calls", fontsize=9.5)
plt.tight_layout(); SUF = ("_hybrid" if HY else "") + ("_partial" if PARTIAL else ""); plt.savefig(f"reports/pr_vs_distance_heuristic{SUF}.png", dpi=130)
json.dump({"true_share_per_bin": tr.tolist(), "avoid_per_bin": npos, "n_per_bin": nn, "res": res}, open(f"reports/pr_vs_distance_heuristic{SUF}.json", "w"), indent=1)
