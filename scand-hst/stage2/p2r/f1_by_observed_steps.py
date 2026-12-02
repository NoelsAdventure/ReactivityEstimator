"""Survey F1 (avoid) by the number of OBSERVED camera steps of the person in the labelled clip (people.csv observed_raw_steps, 1-10 of the 10 raw
steps over ~2.3 s; the rest are gap-filled). Does more observed motion give a better estimate? 399 survey people, 64 avoid.
Left: TRAINED ON rule-v3 + veto (3,672 heuristic people; as v3veto_transfer_survey.py / f1_distance_v3train_survey.py), TESTED on survey, threshold from
survey training folds. Right: survey cross-validation (trained and tested on survey labels; as f1_distance_survey_cv4.py). Models: STARS, Hybrid,
Hybrid + visual cues (seeds 0-2), Hybrid + HST forecast (hybrid_fc_s0). Reference: Heuristic rules (Ours v3) = rule-v3 + veto, Heuristic rules (SNS).
Output reports/f1_by_observed_steps.{png,json}.
Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; SNS_DIR=sns_native_all_filled PYTHONPATH=src:stage2 python stage2/p2r/f1_by_observed_steps.py"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
from pathlib import Path
_t = Path("stage2/v3veto_transfer_survey.py").read_text(); exec(_t.split("res = {}")[0])
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
from ours.cues import cue_feats10
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
_v = Path("stage2/f1_distance_survey_variants.py").read_text(); exec(_v[_v.index("def sns_heuristic"):_v.index("SNSH = sns_heuristic()")])
FCD = OUT.parent.parent / "v1_stage2_fc/stage2a"
# ---- left: trained on rule-v3 + veto ----
def heur(tag_dir, run, cue):
    Xw = _np.vstack([_np.load(tag_dir / run / "latents.npz")[s] for s in ("train", "dev")])[miw[okw]]; Xs = np.load(tag_dir / run / "human_latents_sns_native_all_filled.npy")
    if cue: Xw, Xs = np.hstack([Xw, CUEW]), np.hstack([Xs, CUES])
    sc = _est.make_classifier().fit(Xw, yv3).predict_proba(Xs)[:, 1]; return run_fixed(sc)[1].astype(int)
PL = {"STARS": [heur(OUT, f"stars_release_m_s{k}", 0) for k in range(3)], "Hybrid": [heur(OUT, f"hybrid_release_m_s{k}", 0) for k in range(3)],
      "Hybrid + visual cues": [heur(OUT, f"hybrid_release_m_s{k}", 1) for k in range(3)], "Hybrid + HST forecast": [heur(FCD, "hybrid_fc_s0", 0)]}
# ---- right: survey cross-validation ----
F10 = cue_feats10(np.nan_to_num(hh), np.nan_to_num(bb), hok, bok, np.nan_to_num(z["pos"]), z["robot"][:, None])
CUE10 = np.hstack([F10[ee, ss], hok[ee, ss].mean(-1)[:, None], bok[ee, ss].mean(-1)[:, None]]).astype(np.float64)
FCL = np.load(FCD / "hybrid_fc_s0/human_latents_sns_native_all_filled.npy").astype(np.float64)
XR = {"STARS": LAT["STARS"], "Hybrid": LAT["hybrid"], "Hybrid + visual cues": [np.hstack([L, CUE10]) for L in LAT["hybrid"]], "Hybrid + HST forecast": [FCL]}
PR = {n: [run_lr([x])[1] for x in xs] for n, xs in XR.items()}
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
from ours import labels as _lab, estimator as _est
V3 = _lab.rule_v3_veto(rule, pspd, cosv, dist, bf); SNSH = sns_heuristic()
REF = {"Heuristic rules (Ours v3)": (V3, ("k", ":", "x")), "Heuristic rules (SNS)": (SNSH, ("#7f7f7f", ":", "*"))}
obs = meta.observed_raw_steps.values; edges = [(1, 3), (4, 6), (7, 9), (10, 10)]; names = ["1–3", "4–6", "7–9", "10 (all)"]; NB = len(edges)
BM = [(obs >= a) & (obs <= b_) for a, b_ in edges]; allm = np.ones(N, bool)
def f1m(p, m): tp = ((p == 1) & (y == 1) & m).sum(); fp = ((p == 1) & (y == 0) & m).sum(); fn = ((p == 0) & (y == 1) & m).sum(); return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan
sty = {"STARS": ("#1f77b4", "-", "o"), "Hybrid": ("#d62728", "-", "s"), "Hybrid + visual cues": ("#2ca02c", "-.", "^"), "Hybrid + HST forecast": ("#ff7f0e", "--", "D")}
res = {}; fig, ax = plt.subplots(2, 2, figsize=(15, 8.6), gridspec_kw={"height_ratios": [3, 1]}); xs = np.arange(NB + 1)
for c_, (title, P) in enumerate((("TRAINED ON rule-v3 + veto (3,672 heuristic people), TESTED ON SURVEY\nthreshold from survey training folds", PL),
                                 ("SURVEY CROSS-VALIDATION (trained and tested on survey labels)\n5-fold recording-grouped, C and threshold from training recordings", PR))):
    key = ("heuristic_to_survey", "survey_cv")[c_]; res[key] = {}
    for k_, (n, ps) in enumerate(P.items()):
        A = np.array([[f1m(p, m) for m in BM] + [f1m(p, allm)] for p in ps]); mu = np.nanmean(A, 0); off = (k_ - 1.5) * 0.05; res[key][n] = A.tolist()
        print(key, f"{n:24s}", np.round(mu, 3).tolist())
        ax[0, c_].plot(xs[:NB] + off, mu[:NB], marker=sty[n][2], color=sty[n][0], ls=sty[n][1], ms=6, label=f"{n}  F1 = {mu[-1]:.2f}" + (f" ± {A[:, -1].std(ddof=1):.2f}" if len(A) > 1 else " (seed 0)"))
        ax[0, c_].plot(NB + off, mu[-1], marker=sty[n][2], color=sty[n][0], ms=7)
        if len(A) > 1: ax[0, c_].fill_between(xs[:NB] + off, np.nanmin(A[:, :NB], 0), np.nanmax(A[:, :NB], 0), color=sty[n][0], alpha=0.10, lw=0)
    for n, (p, st) in REF.items():
        v = [f1m(p, m) for m in BM] + [f1m(p, allm)]; res[key][n] = v
        ax[0, c_].plot(xs[:NB], v[:NB], color=st[0], ls=st[1], marker=st[2], ms=8, label=f"{n}  F1 = {v[-1]:.2f}"); ax[0, c_].plot(NB, v[-1], color=st[0], marker=st[2], ms=9)
    ax[0, c_].axvline(NB - 0.5, color="#bbb", lw=0.8); ax[0, c_].set_xticks(xs); ax[0, c_].set_xticklabels(names + ["all"]); ax[0, c_].set_ylim(0, 1); ax[0, c_].grid(alpha=.3)
    ax[0, c_].set_ylabel("F1 (avoid), survey labels"); ax[0, c_].legend(fontsize=8, loc="upper left"); ax[0, c_].set_title(title, fontsize=9.5)
    npos = [int((m & (y == 1)).sum()) for m in BM]; nn = [int(m.sum()) for m in BM]
    ax[1, c_].bar(range(NB), nn, color="#ccc"); ax[1, c_].bar(range(NB), npos, color="#d62728")
    for i in range(NB): ax[1, c_].text(i, nn[i], f"{npos[i]}/{nn[i]}", ha="center", va="bottom", fontsize=8)
    ax[1, c_].set_xticks(range(NB)); ax[1, c_].set_xticklabels(names); ax[1, c_].set_ylim(0, max(nn) * 1.25); ax[1, c_].set_ylabel("people\n(red = avoid)"); ax[1, c_].set_xlabel("observed camera steps of the person in the labelled clip (of 10, ~2.3 s)")
fig.suptitle("Survey F1 (avoid) by number of observed steps: does more observed motion give a better estimate?  399 survey people, 64 avoid; line = mean of encoder seeds 0–2, shaded = range; forecast seed 0", fontsize=10.5)
plt.tight_layout(rect=(0, 0, 1, 0.96)); plt.savefig("reports/f1_by_observed_steps.png", dpi=120)
json.dump({"bins": names, "res": res}, open("reports/f1_by_observed_steps.json", "w"), indent=1, default=float)
