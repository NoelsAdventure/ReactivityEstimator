"""SURVEY-label version of compare_encoders_heuristic.py: STARS vs Hybrid vs Hybrid + visual cues (+ rule-v2, coin flip), person->robot avoid F1,
precision, recall and predicted share by distance. 399 SocialNav-SUB people (64 avoid). Classifier = survey-label LR (p2r_improve.run_lr: 5 folds
grouped by recording, C by inner leave-one-recording-out, threshold from training recordings, class_weight balanced) on each frozen latent, encoder
seeds 0-2 (line = mean, shaded = seed range). Cues = cue_feats10 + observed shares (as f1_distance_survey_variants.py). Distance = person-robot at the
last frame of the labelled clip. Output reports/compare_encoders_survey_{f1,pr}.png + .json.
Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; SNS_DIR=sns_native_all_filled PYTHONPATH=src:stage2 python stage2/compare_encoders_survey.py"""
import json
from pathlib import Path
src = (Path(__file__).parent / "p2r_improve.py").read_text(); head = src[: src.index("res = {}")]
ns = {"__file__": str(Path(__file__).parent / "p2r_improve.py")}; exec(compile(head, "p2r_improve_head", "exec"), ns); globals().update(ns)
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
from ours.cues import cue_feats10
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ee, ss = meta.episode.values, meta.slot.values
cz = np.load(OUT / "sns_native_all_filled/cues.npz"); hh, bb = cz["head"], cz["body"]; hok, bok = np.isfinite(hh), np.isfinite(bb)
F10 = cue_feats10(np.nan_to_num(hh), np.nan_to_num(bb), hok, bok, np.nan_to_num(z["pos"]), z["robot"][:, None])
CUE = np.hstack([F10[ee, ss], hok[ee, ss].mean(-1)[:, None], bok[ee, ss].mean(-1)[:, None]]).astype(np.float64)
d = np.linalg.norm(z["pos"][ee, ss, -1, :2] - z["robot"][ee, -1, :2], axis=1); edges = np.array([0, 2, 3, 4, 5, 6, 8, 100]); b = np.digitize(d, edges) - 1; NB = 7
names = [f"{edges[i]:g}–{edges[i+1]:g}" for i in range(6)] + ["8+"]
X = {"STARS": LAT["STARS"], "STARS + visual cues": [np.hstack([L, CUE]) for L in LAT["STARS"]], "Hybrid": LAT["hybrid"], "Hybrid + visual cues": [np.hstack([L, CUE]) for L in LAT["hybrid"]]}
P = {n: [run_lr([x])[1] for x in xs] for n, xs in X.items()}; P["rule-v2 (reference)"] = [run_fixed(rule)[1]]
sty = {"STARS": ("#1f77b4", "-", "o"), "STARS + visual cues": ("#17becf", "-.", "v"), "Hybrid": ("#d62728", "-", "s"), "Hybrid + visual cues": ("#2ca02c", "-.", "^"), "rule-v2 (reference)": ("#777", ":", ".")}
def stats(pr, m):
    tp = ((pr == 1) & (y == 1) & m).sum(); fp = ((pr == 1) & (y == 0) & m).sum(); fn = ((pr == 0) & (y == 1) & m).sum()
    return (2 * tp / (2 * tp + fp + fn) if (y[m].sum() and tp + fp + fn) else np.nan), (tp / (tp + fp) if tp + fp else np.nan), (tp / (tp + fn) if tp + fn else np.nan), (pr[m] == 1).mean() if m.any() else np.nan
res = {}; ALL = np.ones(len(y), bool)
for n, prs in P.items():
    A = np.array([[stats(pr, b == i) for i in range(NB)] for pr in prs]); O = np.array([stats(pr, ALL) for pr in prs])
    ci = np.percentile([f1(y[i], prs[0][i]) for i in BI], [2.5, 97.5])
    res[n] = {"n_seeds": len(prs), "overall": {k: O[:, j].tolist() for j, k in enumerate(("F1", "precision", "recall", "pred_share"))}, "ci_seed0": ci.tolist(), "bins_mean": np.nanmean(A, 0).tolist(), "bins_per_seed": A.tolist()}
    print(f"{n:22s} F1 {O[:, 0].mean():.3f}" + (f" ± {O[:, 0].std(ddof=1):.3f} {np.round(O[:, 0], 3).tolist()}" if len(prs) > 1 else f" [{ci[0]:.2f},{ci[1]:.2f}]") + f"  P {O[:, 1].mean():.3f}  R {O[:, 2].mean():.3f}  called {O[:, 3].mean():.3f}", np.round(np.nanmean(A[:, :, 0], 0), 2))
rg = np.random.default_rng(0); flips = rg.random((2000, len(y))) < 0.5
cf = np.array([[f1(y[b == i], f_[b == i].astype(int)) if y[b == i].sum() > 0 else np.nan for i in range(NB)] for f_ in flips]); cfa = np.array([f1(y, f_.astype(int)) for f_ in flips])
npos = [int(((b == i) & (y == 1)).sum()) for i in range(NB)]; nn = [int((b == i).sum()) for i in range(NB)]; tr = np.array([y[b == i].mean() for i in range(NB)])
def lab(n, j):
    v = np.array(res[n]["overall"][("F1", "precision", "recall", "pred_share")[j]]); return f"{n}  {v.mean():.2f}" + (f" ± {v.std(ddof=1):.2f}" if len(v) > 1 else "")
def draw(ax, j):
    for n in P:
        A = np.array(res[n]["bins_per_seed"])[:, :, j]; ax.plot(range(NB), np.nanmean(A, 0), marker=sty[n][2], color=sty[n][0], ls=sty[n][1], ms=6, label=lab(n, j))
        if len(A) > 1: ax.fill_between(range(NB), np.nanmin(A, 0), np.nanmax(A, 0), color=sty[n][0], alpha=0.12, lw=0)
def counts(ax):
    ax.bar(range(NB), nn, color="#ccc"); ax.bar(range(NB), npos, color="#d62728")
    for i in range(NB): ax.text(i, nn[i], f"{npos[i]}/{nn[i]}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, max(nn) * 1.18); ax.set_ylabel("people\n(red = avoid)"); ax.set_xticks(range(NB)); ax.set_xticklabels(names); ax.set_xlabel("person–robot distance at last frame of the labelled clip (m)")
HEAD = f"SURVEY labels (399 people, {int(y.sum())} avoid)\nsurvey-label LR, 5-fold recording-grouped CV, C and threshold from training recordings\nencoder seeds 0–2 (line = mean, shaded = range); rule-v2 = fixed rule"
fig, ax = plt.subplots(2, 1, figsize=(8, 7.3), gridspec_kw={"height_ratios": [3, 1]}, sharex=True); draw(ax[0], 0)
ax[0].fill_between(range(NB), np.nanpercentile(cf, 5, 0), np.nanpercentile(cf, 95, 0), color="#000", alpha=0.08, lw=0); ax[0].plot(range(NB), np.nanmean(cf, 0), color="#000", lw=1, marker="x", ms=6, label=f"coin flip (50% avoid)  {cfa.mean():.2f}")
for i in range(NB):
    if npos[i] == 0: ax[0].text(i, 0.03, "no avoid\nlabels", ha="center", fontsize=7, color="#666")
ax[0].set_ylabel("F1 (avoid)"); ax[0].set_ylim(-0.02, 1.0); ax[0].grid(alpha=.3); ax[0].legend(fontsize=8, title="model  F1", title_fontsize=8)
ax[0].set_title("Person→robot avoid F1 by distance: STARS, Hybrid and visual cues\n" + HEAD, fontsize=9); counts(ax[1]); R = Path(__file__).resolve().parents[1] / "reports"
plt.tight_layout(); plt.savefig(R / "compare_encoders_survey_f1.png", dpi=130)
fig, ax = plt.subplots(4, 1, figsize=(8, 11.5), sharex=True, gridspec_kw={"height_ratios": [2, 2, 2, 1]})
for r_, (j, yl) in enumerate(((1, "precision (avoid)\nof people called avoid,\nshare truly avoid"), (2, "recall (avoid)\nof true avoiders,\nshare caught"), (3, "share of people\ncalled avoid"))):
    draw(ax[r_], j); ax[r_].set_ylabel(yl); ax[r_].set_ylim(-0.02, 1.02); ax[r_].grid(alpha=.3)
ax[2].plot(range(NB), tr, color="#000", lw=2.5, marker="*", ms=10, label=f"TRUE avoid share  {y.mean():.2f}")
for a in ax[:3]: a.legend(fontsize=7.5, loc="upper right")
ax[0].set_title("Precision, recall, predicted share: STARS, Hybrid and visual cues\n" + HEAD + "\npredicted share above the black TRUE line = over-calls avoid", fontsize=9); counts(ax[3])
plt.tight_layout(); plt.savefig(R / "compare_encoders_survey_pr.png", dpi=130)
json.dump({"true_share_per_bin": tr.tolist(), "avoid_per_bin": npos, "n_per_bin": nn, "coin_flip_F1": float(cfa.mean()), "coin_flip_bins": np.nanmean(cf, 0).tolist(), "res": res}, open(R / "compare_encoders_survey.json", "w"), indent=1, default=float)
