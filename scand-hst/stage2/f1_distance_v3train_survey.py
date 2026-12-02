"""Survey F1 (avoid) by person-robot distance for 6 models TRAINED ON the heuristic rule-v3 + veto labels (3,672 camera-matched people, 887 avoid; no survey
label used for training), TESTED on the 399 SURVEY people (64 avoid). Same training as v3veto_transfer_survey.py: standardised LR (C=0.3, balanced) on the frozen
latent [+ 12 camera cue features]. Threshold: chosen on the survey training recordings of each of 5 recording-grouped folds (p2r_improve.run_fixed), no veto.
Models: STARS, STARS + visual cues, Hybrid, Hybrid + visual cues (encoder seeds 0-2), STARS + HST forecast (stars_fc_s0), Hybrid + HST forecast (hybrid_fc_s0)
(forecast runs: seed 0 only, the only ones with survey latents). Reference: rule-v3 + veto applied directly to the survey people.
Output reports/f1_distance_v3train_survey.{png,json}.
Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; SNS_DIR=sns_native_all_filled PYTHONPATH=src:stage2 python stage2/f1_distance_v3train_survey.py"""
from pathlib import Path
_t = Path("stage2/v3veto_transfer_survey.py").read_text(); exec(_t.split("res = {}")[0])
import os, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
FCD = OUT.parent.parent / "v1_stage2_fc/stage2a"
def ldf(d_, run): return _np.vstack([_np.load(d_ / run / "latents.npz")[s] for s in ("train", "dev")])[miw[okw]], np.load(d_ / run / "human_latents_sns_native_all_filled.npy")
MODELS = {"STARS": [(OUT, f"stars_release_m_s{k}", 0) for k in range(3)], "STARS + visual cues": [(OUT, f"stars_release_m_s{k}", 1) for k in range(3)],
          "Hybrid": [(OUT, f"hybrid_release_m_s{k}", 0) for k in range(3)], "Hybrid + visual cues": [(OUT, f"hybrid_release_m_s{k}", 1) for k in range(3)],
          "STARS + HST forecast": [(FCD, "stars_fc_s0", 0)], "Hybrid + HST forecast": [(FCD, "hybrid_fc_s0", 0)]}
ONLY = os.environ.get("ONLY"); MODELS = {k: v for k, v in MODELS.items() if k in ONLY.split(",")} if ONLY else MODELS; SUFO = os.environ.get("SUFO", "")
PR = {}
for n, lst in MODELS.items():
    PR[n] = []
    for d_, run, cue in lst:
        Xw, Xs = ldf(d_, run)
        if cue: Xw, Xs = np.hstack([Xw, CUEW]), np.hstack([Xs, CUES])
        sc = _est.make_classifier().fit(Xw, yv3).predict_proba(Xs)[:, 1]
        PR[n].append(run_fixed(sc)[1].astype(int))
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
from ours import labels as _lab, estimator as _est
RULE = _lab.rule_v3_veto(rule, pspd, cosv, dist, bf)
dd = np.linalg.norm(z["pos"][ee, ss, -1, :2] - z["robot"][ee, -1, :2], axis=1); edges = np.array([0, 2, 3, 4, 5, 100]); b = np.digitize(dd, edges) - 1; NB = 5
names = ["0–2", "2–3", "3–4", "4–5", ">5"]
import os
AG = meta[[f"pa{i}" for i in range(5)]].values.max(1); AGMIN = float(os.environ.get("AGREE_GT", "0")); M = AG > AGMIN; SUF = f"_agree{int(AGMIN * 100)}" if AGMIN > 0 else ""
print(f"scoring on {M.sum()} people, {int(y[M].sum())} avoid (agreement > {AGMIN})")
def f1m(p, m): m = m & M; tp = ((p == 1) & (y == 1) & m).sum(); fp = ((p == 1) & (y == 0) & m).sum(); fn = ((p == 0) & (y == 1) & m).sum(); return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan
allm = np.ones(len(y), bool); res = {}
for n, ps in PR.items():
    A = np.array([[f1m(p, b == i) for i in range(NB)] + [f1m(p, allm)] for p in ps]); res[n] = {"n_seeds": len(ps), "f1_per_seed": A.tolist(), "mean": np.nanmean(A, 0).tolist(), "called": [int(p.sum()) for p in ps]}
    print(f"{n:24s} all {A[:, -1].mean():.3f} seeds {np.round(A[:, -1], 3).tolist()} | bins {np.round(np.nanmean(A[:, :NB], 0), 3).tolist()} | called {res[n]['called']}")
rr = [f1m(RULE, b == i) for i in range(NB)] + [f1m(RULE, allm)]; print("rule-v3 + veto direct", np.round(rr, 3).tolist())
_v = Path("stage2/f1_distance_survey_variants.py").read_text(); exec(_v[_v.index("def sns_heuristic"):_v.index("SNSH = sns_heuristic()")])
SNSH = sns_heuristic(); print("SNS heuristic calls avoid", int(SNSH.sum()))
rr2 = [f1m(SNSH, b == i) for i in range(NB)] + [f1m(SNSH, allm)]; print("SNS heuristic (path crossing) direct", np.round(rr2, 3).tolist())
sty = {"STARS": ("#1f77b4", "-", "o"), "STARS + visual cues": ("#17becf", "-.", "v"), "Hybrid": ("#d62728", "-", "s"), "Hybrid + visual cues": ("#2ca02c", "-.", "^"), "STARS + HST forecast": ("#8c564b", "--", "P"), "Hybrid + HST forecast": ("#ff7f0e", "--", "D")}
npos = [int(((b == i) & (y == 1) & M).sum()) for i in range(NB)]; nn = [int(((b == i) & M).sum()) for i in range(NB)]
fig, ax = plt.subplots(2, 1, figsize=(9, 8.4), gridspec_kw={"height_ratios": [3, 1]}); xs = np.arange(NB + 1)
for k_, (n, r) in enumerate(res.items()):
    A = np.array(r["f1_per_seed"]); mu = np.nanmean(A, 0); off = (k_ - 2.5) * 0.05
    lab = f"{n}  F1 = {mu[-1]:.2f}" + (f" ± {A[:, -1].std(ddof=1):.2f}" if len(A) > 1 else " (seed 0)")
    ax[0].plot(xs[:NB] + off, mu[:NB], marker=sty[n][2], color=sty[n][0], ls=sty[n][1], ms=6, label=lab); ax[0].plot(NB + off, mu[-1], marker=sty[n][2], color=sty[n][0], ms=7)
    if len(A) > 1: ax[0].fill_between(xs[:NB] + off, np.nanmin(A[:, :NB], 0), np.nanmax(A[:, :NB], 0), color=sty[n][0], alpha=0.10, lw=0)
ax[0].plot(xs[:NB], rr[:NB], color="k", ls=":", marker="x", label=f"Heuristic rules (Ours v3)  F1 = {rr[-1]:.2f}"); ax[0].plot(xs[:NB], rr2[:NB], color="#7f7f7f", ls=":", marker="*", ms=8, label=f"Heuristic rules (SNS)  F1 = {rr2[-1]:.2f}"); ax[0].plot(NB, rr2[-1], color="#7f7f7f", marker="*", ms=10); ax[0].plot(NB, rr[-1], color="k", marker="x", ms=8); ax[0].axvline(NB - 0.5, color="#bbb", lw=0.8)
pass  # coin flip line removed
ax[0].set_xticks(xs); ax[0].set_xticklabels(names + ["all"]); ax[0].set_ylim(0, 1.0); ax[0].set_ylabel("F1 (avoid), survey labels"); ax[0].grid(alpha=.3); ax[0].legend(fontsize=8, loc="upper right")
ax[0].set_title("Trained on rule-v3 + veto (3,672 heuristic people, 887 avoid), tested on SURVEY labels\n(" + (f"agreement > {AGMIN:.0%}: {M.sum()} of 399 people, {int(y[M].sum())} of 64 avoid" if AGMIN > 0 else "399 people, 64 avoid") + ")\n"
                "LR (C=0.3, balanced) on frozen latent [+ 12 camera cues]; threshold from survey training folds (5 recording-grouped); no veto\n"
                "line = mean of encoder seeds 0–2, shaded = range; forecast models seed 0 only", fontsize=9)
ax[1].bar(range(NB), nn, color="#ccc"); ax[1].bar(range(NB), npos, color="#d62728")
for i in range(NB): ax[1].text(i, nn[i], f"{npos[i]}/{nn[i]}", ha="center", va="bottom", fontsize=8)
ax[1].set_xticks(range(NB)); ax[1].set_xticklabels(names); ax[1].set_ylim(0, max(nn) * 1.25); ax[1].set_ylabel("people\n(red = avoid)"); ax[1].set_xlabel("person–robot distance at last frame of the labelled clip (m)")
plt.tight_layout(); plt.savefig(f"reports/f1_distance_v3train_survey{SUF}{SUFO}.png", dpi=125)
json.dump({"bins": names, "avoid_per_bin": npos, "n_per_bin": nn, "res": res, "rule_v3_veto_direct": rr, "sns_heuristic_direct": rr2}, open(f"reports/f1_distance_v3train_survey{SUF}{SUFO}.json", "w"), indent=1, default=float)
