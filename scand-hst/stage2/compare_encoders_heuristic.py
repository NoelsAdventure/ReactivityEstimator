"""STARS vs Hybrid vs Hybrid + visual cues vs Hybrid + HST forecast (+ coin flip): person->robot avoid F1, precision, recall and predicted share by
distance, HEURISTIC rule-v2 labels. Same people / classifier as f1_distance_heuristic_variants.py: 3,672 MT-matched people, LR C=0.3 balanced,
5-fold recording-grouped CV, threshold 0.5. STARS = stars_release_m_s0-2, Hybrid = hybrid_release_m_s0-2, cues = 12 camera head/body-yaw features
(classify_table.camera_feats) appended to the Hybrid latent; Hybrid + forecast = FC_RUNS (default hybrid_fc_s0, the original seed-0 run; after the
leak-closed runs finish: FC_RUNS=hybrid_none_obs_s0,hybrid_none_obs_s1,hybrid_none_obs_s2). Multi-seed models: line = mean, shaded = seed range.
Output reports/compare_encoders_heuristic_{f1,pr}.png + .json. Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; python stage2/compare_encoders_heuristic.py"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, "src"); sys.path.insert(0, "stage2")
from sklearn.metrics import f1_score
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
LABEL = os.environ.get("LABEL", "rulev2")   # rulev2 | v3veto: rule-v3 + veto (rule-v2 OR head-on walker < 5 m; NOT avoid if body facing cos < -0.5 or no body yaw, or walking the robot's way)
LBL_INFO = {}
if LABEL == "v3veto":
    from scand_hst.mt.retrack_vitdet import OUT as TRK
    RF_ = robot_feats(z["target"], z["rec"], z["t0_ns"])[ok]; pspd_, cosv_, dist_ = RF_[:, 5], RF_[:, 11], RF_[:, 0]
    bf = np.full(int(ok.sum()), np.nan); cache = {}
    for j, i in enumerate(np.where(ok)[0]):
        rec = int(z["rec"][i])
        if rec not in cache: d_ = pd.read_parquet(TRK / f"rec{rec}" / "tracks.parquet"); cache[rec] = {k_: g_.sort_values("t_ns") for k_, g_ in d_.groupby("vtrack")}
        tr_ = cache[rec].get(int(z["track"][i]))
        if tr_ is None: continue
        w = tr_[(tr_.t_ns >= z["t0_ns"][i]) & (tr_.t_ns <= z["t0_ns"][i] + int(1.8e9)) & np.isfinite(tr_.body_yaw)]
        if len(w) == 0: continue
        r_ = w.iloc[-1]; yaw = r_.body_yaw + r_.rob_a; bf[j] = np.cos(yaw - np.arctan2(r_.rob_y - r_.py, r_.rob_x - r_.px))
    sameway_ = (pspd_ >= 0.3) & (cosv_ > 0.7); headon_ = (pspd_ >= 0.3) & (cosv_ < -0.7)
    veto_ = np.isnan(bf) | (bf < -0.5) | sameway_; v3 = (y.astype(bool) | (headon_ & (dist_ < 5))) & ~veto_
    LBL_INFO = {"rulev2_avoid": int(y.sum()), "added_by_headon": int(((headon_ & (dist_ < 5)) & ~y.astype(bool)).sum()), "veto_people": int(veto_.sum()), "removed_by_veto": int((y.astype(bool) & veto_).sum()),
                "no_body_yaw": int(np.isnan(bf).sum()), "facing_away": int((bf < -0.5).sum()), "same_direction": int(sameway_.sum()), "v3veto_avoid": int(v3.sum())}
    print("label rule-v3 + veto:", LBL_INFO); y = v3.astype(int)
d = robot_feats(z["target"], z["rec"], z["t0_ns"])[:, 0][ok]; edges = np.array([0, 2, 3, 4, 5, 6, 8, 25]); b = np.digitize(d, edges) - 1; NB = 7
names = [f"{edges[i]:g}–{edges[i+1]:g}" for i in range(6)] + ["8+"]
FC = OUT.parent.parent / "v1_stage2_fc/stage2a"; ld = lambda dd, r: np.vstack([np.load(dd / r / "latents.npz")[s] for s in ("train", "dev")])[mi[ok]]
CUE = ct.camera_feats(meta, z)[ok]; HYB = [ld(OUT, f"hybrid_release_m_s{k}") for k in range(3)]
FCR = os.environ.get("FC_RUNS", "hybrid_fc_s0").split(",")
SFCR = os.environ.get("SFC_RUNS", "stars_fc_s0").split(","); STA = [ld(OUT, f"stars_release_m_s{k}") for k in range(3)]
X = {"STARS": STA, "STARS + visual cues": [np.hstack([x_, CUE]) for x_ in STA], "STARS + HST forecast": [ld(FC, r) for r in SFCR], "Hybrid": HYB, "Hybrid + visual cues": [np.hstack([x_, CUE]) for x_ in HYB], "Hybrid + HST forecast": [ld(FC, r) for r in FCR]}
X["MT"] = [Bl["lat0"][ok]]; X["MT (pose)"] = [Bl["lat1"][ok]]
ONLY = os.environ.get("ONLY"); X = {k: v for k, v in X.items() if k in ONLY.split(",")} if ONLY else X; SUFO = os.environ.get("SUFO", "")
sty = {"MT": ("#9467bd", "--", "x"), "MT (pose)": ("#e377c2", "--", "+"), "STARS": ("#1f77b4", "-", "o"), "STARS + visual cues": ("#17becf", "-.", "v"), "STARS + HST forecast": ("#8c564b", "--", "P"), "Hybrid": ("#d62728", "-", "s"), "Hybrid + visual cues": ("#2ca02c", "-.", "^"), "Hybrid + HST forecast": ("#ff7f0e", "--", "D")}
def stats(pr, m):
    tp = ((pr == 1) & (y == 1) & m).sum(); fp = ((pr == 1) & (y == 0) & m).sum(); fn = ((pr == 0) & (y == 1) & m).sum()
    f = f1_score(y[m], pr[m], zero_division=0) if y[m].sum() else np.nan
    return f, (tp / (tp + fp) if tp + fp else np.nan), (tp / (tp + fn) if tp + fn else np.nan), (pr[m] == 1).mean() if m.any() else np.nan
res = {}; ALL = np.ones(len(y), bool); P = {n: [ct.cv(x, y, g, True)[0] for x in xs] for n, xs in X.items()}
for n, prs in P.items():
    A = np.array([[stats(pr, b == i) for i in range(NB)] for pr in prs]); O = np.array([stats(pr, ALL) for pr in prs])
    res[n] = {"n_seeds": len(prs), "overall": {k: O[:, j].tolist() for j, k in enumerate(("F1", "precision", "recall", "pred_share"))}, "bins_mean": np.nanmean(A, 0).tolist(), "bins_per_seed": A.tolist()}
    print(f"{n:22s} F1 {O[:, 0].mean():.3f}" + (f" ± {O[:, 0].std(ddof=1):.3f}" if len(prs) > 1 else "") + f"  P {O[:, 1].mean():.3f}  R {O[:, 2].mean():.3f}  called {O[:, 3].mean():.3f}", np.round(np.nanmean(A[:, :, 0], 0), 2))
rg = np.random.default_rng(0); flips = rg.random((2000, len(y))) < 0.5
cf = np.array([[f1_score(y[b == i], f_[b == i]) if y[b == i].sum() > 0 else np.nan for i in range(NB)] for f_ in flips]); cfa = np.array([f1_score(y, f_) for f_ in flips])
npos = [int(((b == i) & (y == 1)).sum()) for i in range(NB)]; nn = [int((b == i).sum()) for i in range(NB)]; tr = np.array([y[b == i].mean() for i in range(NB)])
def lab(n, j):
    v = np.array(res[n]["overall"][("F1", "precision", "recall", "pred_share")[j]]); return f"{n}  {v.mean():.2f}" + (f" ± {v.std(ddof=1):.2f}" if len(v) > 1 else " (seed 0)")
def draw(ax, j):
    for n in X:
        A = np.array(res[n]["bins_per_seed"])[:, :, j]; mu = np.nanmean(A, 0)
        ax.plot(range(NB), mu, marker=sty[n][2], color=sty[n][0], ls=sty[n][1], ms=6, label=lab(n, j))
        if len(A) > 1: ax.fill_between(range(NB), np.nanmin(A, 0), np.nanmax(A, 0), color=sty[n][0], alpha=0.12, lw=0)
def counts(ax):
    ax.bar(range(NB), nn, color="#ccc"); ax.bar(range(NB), npos, color="#d62728")
    for i in range(NB): ax.text(i, nn[i], f"{npos[i]}/{nn[i]}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, max(nn) * 1.18); ax.set_ylabel("people\n(red = avoid)"); ax.set_xticks(range(NB)); ax.set_xticklabels(names); ax.set_xlabel("person–robot distance at last observed frame (m)")
SUFL = "_v3veto" if LABEL == "v3veto" else ""
FCTXT = "forecast models: seed 0 (original runs)" if len(FCR) == 1 else "Hybrid + forecast: leak-closed, seeds 0–2"
LTXT = f"rule-v3 + veto; 3,672 people, {int(y.sum())} avoid" if LABEL == "v3veto" else "rule-v2; 3,672 people, 490 avoid"
HEAD = f"HEURISTIC labels ({LTXT})\nLR (C=0.3, balanced), 5-fold recording-grouped CV, threshold 0.5\nencoder seeds 0–2 (line = mean, shaded = range); {FCTXT}"
fig, ax = plt.subplots(2, 1, figsize=(8, 7), gridspec_kw={"height_ratios": [3, 1]}, sharex=True); draw(ax[0], 0)
ax[0].fill_between(range(NB), np.nanpercentile(cf, 5, 0), np.nanpercentile(cf, 95, 0), color="#000", alpha=0.08, lw=0)
ax[0].plot(range(NB), np.nanmean(cf, 0), color="#000", lw=1, marker="x", ms=6, label=f"coin flip (50% avoid)  {cfa.mean():.2f}")
for i in range(NB):
    if npos[i] == 0: ax[0].text(i, 0.03, "no avoid\nlabels", ha="center", fontsize=7, color="#666")
ax[0].set_ylabel("F1 (avoid)"); ax[0].set_ylim(-0.02, 1.0); ax[0].grid(alpha=.3); ax[0].legend(fontsize=8, title="model  F1", title_fontsize=8)
ax[0].set_title("Person→robot avoid F1 by distance: STARS vs Hybrid variants\n" + HEAD, fontsize=9); counts(ax[1]); plt.tight_layout(); plt.savefig(f"reports/compare_encoders_heuristic{SUFL}{SUFO}_f1.png", dpi=130)
fig, ax = plt.subplots(4, 1, figsize=(8, 11), sharex=True, gridspec_kw={"height_ratios": [2, 2, 2, 1]})
for r_, (j, yl) in enumerate(((1, "precision (avoid)\nof people called avoid,\nshare truly avoid"), (2, "recall (avoid)\nof true avoiders,\nshare caught"), (3, "share of people\ncalled avoid"))):
    draw(ax[r_], j); ax[r_].set_ylabel(yl); ax[r_].set_ylim(-0.02, 1.02); ax[r_].grid(alpha=.3)
ax[2].plot(range(NB), tr, color="#000", lw=2.5, marker="*", ms=10, label=f"TRUE avoid share  {y.mean():.2f}")
for a in ax[:3]: a.legend(fontsize=7.5, loc="upper right")
ax[0].set_title("Does the classifier lean toward avoid? Precision, recall, predicted share: STARS vs Hybrid variants\n" + HEAD + "\npredicted share above the red TRUE line = over-calls avoid", fontsize=9)
counts(ax[3]); plt.tight_layout(); plt.savefig(f"reports/compare_encoders_heuristic{SUFL}{SUFO}_pr.png", dpi=130)
json.dump({"label": LABEL, "label_info": LBL_INFO, "fc_runs": FCR, "stars_fc_runs": SFCR, "true_share_per_bin": tr.tolist(), "avoid_per_bin": npos, "n_per_bin": nn, "coin_flip_F1": float(cfa.mean()), "coin_flip_bins": np.nanmean(cf, 0).tolist(), "res": res},
          open(f"reports/compare_encoders_heuristic{SUFL}{SUFO}.json", "w"), indent=1)
