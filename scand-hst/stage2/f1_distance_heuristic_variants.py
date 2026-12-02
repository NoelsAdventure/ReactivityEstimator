"""HEURISTIC labels, person->robot F1 (avoid) vs distance: STARS vs STARS + HST forecast vs STARS + visual cues (camera body/head yaw vs bearing to robot, classify_table.camera_feats), plus a coin flip.
Same people / labels / classifier as reports/f1_vs_distance_stars_hybrid.png: 3,672 MT camera windows matched to STARS train+dev nodes,
STARS HEURISTIC person->robot labels (avoid vs rest), frozen seed-0 latents, standardised LR C=0.3 balanced, recording-grouped 5-fold CV.
Optional: WEIGHTED_RUN=<run dir in v1_stage2_fc/stage2a> adds STARS + ACI-weighted forecast attention -> *_weighted.png/json (q0 chosen on dev; dev people are
also in this CV, so its number is slightly optimistic).
Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; [WEIGHTED_RUN=...] python stage2/f1_distance_heuristic_variants.py
"""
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
CUE = ct.camera_feats(meta, z)[ok]; S0 = ld(OUT, "stars_release_m_s0")
import os
S3 = os.environ.get("SEEDS3") == "1"
ENC = os.environ.get("ENC", "stars")   # ENC=hybrid: same figure with the Hybrid encoder (hybrid_release_m_s*, hybrid_none_obs_s*, hybrid_norm_h_f1_obs_s*); lines renamed Hybrid ...
HY = ENC == "hybrid"; PARTIAL = os.environ.get("PARTIAL") == "1"   # PARTIAL=1 (Hybrid, before the leak-closed runs exist): forecast = hybrid_fc_s0 (seed 0, original), no weighted line
NM = (lambda n: n.replace("STARS", "Hybrid")) if HY else (lambda n: n)
WR = None if PARTIAL else (os.environ.get("WEIGHTED_RUN") or (("hybrid_norm_h_f1_obs_s0" if HY else "aci_norm_h_f1_obs_s0") if S3 else None))   # ACI-weighted forecast attention run (stars_run.py --aci ...), q0 chosen on dev (aci_attn_eval.py --dev)
if S3:
    _b, _f, _w = ("hybrid_release_m", "hybrid_none_obs", "hybrid_norm_h_f1_obs") if HY else ("stars_release_m", "aci_none_obs", "aci_norm_h_f1_obs")
    SS = [ld(OUT, f"{_b}_s{k}") for k in range(3)]
    X = {"STARS": SS, "STARS + HST forecast": [ld(FC, "hybrid_fc_s0")] if PARTIAL else [ld(FC, f"{_f}_s{k}") for k in range(3)]} | ({} if PARTIAL else {"STARS + weighted forecast": [ld(FC, f"{_w}_s{k}") for k in range(3)]}) | {
         "STARS + visual cues": [np.hstack([x_, CUE]) for x_ in SS]}
else:
    X = {"STARS": [S0], "STARS + HST forecast": [ld(FC, "stars_fc_s0")]}
    if WR: X["STARS + weighted forecast"] = [ld(FC, WR)]
    X["STARS + visual cues"] = [np.hstack([S0, CUE])]
ONLY = [x for x in os.environ.get("ONLY", "").split(",") if x]   # e.g. ONLY="STARS,STARS + HST forecast,STARS + weighted forecast" (coin flip kept)
if ONLY: X = {k: v for k, v in X.items() if k in ONLY}
sty = {"STARS": ("#1f77b4", "-", "o"), "STARS + HST forecast": ("#ff7f0e", "--", "s"), "STARS + weighted forecast": ("#9467bd", "-", "D"), "STARS + visual cues": ("#2ca02c", "-.", "^")}
d = robot_feats(z["target"], z["rec"], z["t0_ns"])[:, 0][ok]
edges = np.array([0, 2, 3, 4, 5, 6, 8, 25]); b = np.digitize(d, edges) - 1
names = [f"{edges[i]:g}–{edges[i+1]:g}" for i in range(6)] + ["8+"]

fig, ax = plt.subplots(2, 1, figsize=(7.5, 7.3 if os.environ.get("WEIGHTED_RUN") else 6.5), gridspec_kw={"height_ratios": [3, 1]}, sharex=True); res = {}
for n, xs in X.items():
    PR = [ct.cv(x, y, g, True)[0] for x in xs]; FA = np.array([f1_score(y, pr) for pr in PR])
    FB = np.array([[f1_score(y[b == i], pr[b == i], zero_division=0) if y[b == i].sum() > 0 else np.nan for i in range(7)] for pr in PR]); f = np.nanmean(FB, 0)
    uc = np.unique(g); rgb = np.random.default_rng(0); BI = [np.concatenate([np.where(g == c)[0] for c in rgb.choice(uc, len(uc))]) for _ in range(300)]; ci = np.percentile([f1_score(y[i], PR[0][i]) for i in BI], [2.5, 97.5])
    res[n] = {"overall": float(FA.mean()), "per_seed": FA.tolist(), "sd": float(FA.std(ddof=1)) if len(FA) > 1 else None, "ci_seed0": ci.tolist(), "bins": f.tolist(), "bins_per_seed": FB.tolist()}
    print(n, round(FA.mean(), 3), np.round(FA, 3).tolist(), np.round(f, 2))
    lab = f"{NM(n)}  F1 {FA.mean():.2f} \u00b1 {FA.std(ddof=1):.2f}" if len(FA) > 1 else f"{NM(n)}  F1 {FA[0]:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]"
    ax[0].plot(range(7), f, marker=sty[n][2], ms=7, color=sty[n][0], ls=sty[n][1], label=lab)
    if len(FA) > 1: ax[0].fill_between(range(7), np.nanmin(FB, 0), np.nanmax(FB, 0), color=sty[n][0], alpha=0.12, lw=0)
BK = None
if WR:   # uncertainty penalty b_k = -log(1 + q_k / q0) on the forecast keys of person<->robot edges (person's own radius), for the people in this figure
    rj = json.load(open(FC / WR / "run.json"))["aci_attention"]
    if "kind" not in rj: rj = dict(rj, kind=rj["aci"], q0=rj["q0_per_horizon_m"])   # Hybrid run.json layout
    q0 = np.asarray(rj["q0"], float); base = rj["kind"].replace("_h", "")
    rad = np.load(FC.parent / ("aci_radii_norm.npz" if base == "norm" else "aci_radii.npz"))
    qa = rad["q_norm"] if base == "norm" else rad["q_pooled" if base == "pooled" else "q_dist"]
    qp = qa[np.array(er)[mi[ok]], np.array(sl)[mi[ok]]]; bk = -np.log1p(qp / q0)   # [people, 12]
    BK = {"q0_m": q0.tolist(), "kind": rj["kind"], "factor": rj["factor"], "mean_b_all": float(bk.mean()), "mean_b_per_horizon": bk.mean(0).tolist(), "mean_weight_all": float(np.exp(bk).mean()),
          "mean_b_per_bin": [float(bk[b == i].mean()) if (b == i).any() else None for i in range(7)]}
    print("b_k:", {k: (np.round(v, 3) if isinstance(v, (list, float)) else v) for k, v in BK.items()})
    tx = (f"weighted forecast: penalty b_k = −log(1 + q_k/q0{'_k' if q0.ndim else ''}) on each forecast step\n" +
          (f"q_k = {'per-person' if base == 'norm' else 'distance-group'} ACI radius; q0_k = offline 90% radius of step k (train recordings): {q0[0]:.2f} m at 0.33 s → {q0[-1]:.2f} m at 4 s\n" if q0.ndim else
           f"q_k = {'per-person' if base == 'norm' else 'distance-group'} ACI radius, q0 = {float(q0):.2f} m for every step (= {rj['factor']:g} × train median {rj['q_ref']:.2f} m)\n") +
          f"mean b_k = {BK['mean_b_all']:.2f}  (attention weight ×{BK['mean_weight_all']:.2f});  0.33 s: {BK['mean_b_per_horizon'][0]:.2f}  →  4 s: {BK['mean_b_per_horizon'][-1]:.2f}\n"
          "mean b_k by distance bin: " + "  ".join(f"{v:.2f}" if v is not None else "–" for v in BK["mean_b_per_bin"]))
    fig.text(0.5, 0.008, tx, ha="center", va="bottom", fontsize=7.4, color="#5b3a8f", bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#9467bd", alpha=0.95))
npos = [int(((b == i) & (y == 1)).sum()) for i in range(7)]; nn = [int((b == i).sum()) for i in range(7)]
rg = np.random.default_rng(0); flips = rg.random((2000, len(y))) < 0.5
cf_all = np.array([f1_score(y, f_) for f_ in flips])
cf = np.array([[f1_score(y[b == i], f_[b == i]) if y[b == i].sum() > 0 else np.nan for i in range(7)] for f_ in flips])
cm, clo, chi = np.nanmean(cf, 0), np.nanpercentile(cf, 5, 0), np.nanpercentile(cf, 95, 0)
ax[0].fill_between(range(7), clo, chi, color="#000", alpha=0.08, lw=0)
ax[0].plot(range(7), cm, color="#000", lw=1, marker="x", ms=6, label=f"coin flip (50% avoid)  F1 {cf_all.mean():.2f} [{np.percentile(cf_all, 5):.2f}, {np.percentile(cf_all, 95):.2f}]")
res["coin flip"] = {"overall": float(cf_all.mean()), "bins": cm.tolist()}; print("coin flip", round(cf_all.mean(), 3), np.round(cm, 2))
ax[1].bar(range(7), nn, color="#ccc"); ax[1].bar(range(7), npos, color="#d62728")
for i in range(7):
    ax[1].text(i, nn[i], f"{npos[i]}/{nn[i]}", ha="center", va="bottom", fontsize=8)
    if npos[i] == 0: ax[0].text(i, 0.03, "no avoid\nlabels", ha="center", fontsize=7, color="#666")
SEEDTXT = "seeds 0\u20132: line = mean, shaded = range" if S3 else "seed 0"; CITXT = ("\u00b1 = SD over seeds; [ ] = 95% CI (single run); forecast model: seed 0, original" if PARTIAL else "\u00b1 = SD over seeds; forecast models: leak-closed (--obs-only)") if S3 else "[ ] = recording-bootstrap 95% CI"
ax[0].set_title(f"Person\u2192robot avoid: F1 by distance, HEURISTIC labels (rule-v2; 3,672 people, 490 avoid)\nLR (C=0.3, balanced) on frozen {'Hybrid' if HY else 'STARS'} latents ({SEEDTXT})\n5-fold recording-grouped CV, threshold 0.5; grey band = coin flip 5\u201395%\n{CITXT}", fontsize=9.5)
ax[0].set_ylabel("F1 (avoid)"); ax[0].set_ylim(-0.02, 1.0); ax[0].grid(alpha=.3); ax[0].legend(fontsize=8)
ax[1].set_ylabel("people\n(red = avoid)"); ax[1].set_ylim(0, max(nn) * 1.15); ax[1].set_xticks(range(7)); ax[1].set_xticklabels(names)
ax[1].set_xlabel("person–robot distance at last observed frame (m)")
plt.tight_layout(rect=(0, 0.1 if WR else 0, 1, 1)); SUF = ("_3seeds" if S3 else ("_weighted" if WR else "")) + ("_only3" if ONLY else "") + ("_hybrid" if HY else "") + ("_partial" if PARTIAL else ""); plt.savefig(f"reports/f1_vs_distance_heuristic_stars_variants{SUF}.png", dpi=130)
json.dump({"weighted_run": WR, "penalty": BK, "n": int(ok.sum()), "avoid_per_bin": npos, "n_per_bin": nn, "res": res}, open(f"reports/f1_vs_distance_heuristic_stars_variants{SUF}.json", "w"), indent=1, default=float)
