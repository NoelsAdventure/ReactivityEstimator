"""SURVEY cross-validation, 4 models: classifiers TRAINED AND TESTED ON SURVEY LABELS (399 SocialNav-SUB people, 64 avoid), survey-label LR exactly as
compare_encoders_survey.py (p2r_improve.run_lr: 5 folds grouped by recording, C by inner leave-one-recording-out, threshold from training recordings,
class_weight balanced). Models: STARS, Hybrid, Hybrid + visual cues (cue_feats10 + observed head/body shares), encoder seeds 0-2; Hybrid + HST forecast
(hybrid_fc_s0, seed 0). Reference lines (no learning): Heuristic rules (Ours v3) = rule-v3 + veto; Heuristic rules (SNS) = SocialNav-SUB run_heuristic.py
path crossing. Distance = person-robot at the last frame of the labelled clip. Legend: F1 = mean +- sd over encoder seeds.
Output reports/f1_distance_survey_cv4.{png,json}.
Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; SNS_DIR=sns_native_all_filled PYTHONPATH=src:stage2 python stage2/f1_distance_survey_cv4.py"""
import json
from pathlib import Path
_s = Path("stage2/scenario_heuristic.py").read_text(); exec(_s.split("GA, GB, GC")[0].replace("Path(__file__)", 'Path("stage2/scenario_heuristic.py").resolve()'))
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
from ours.cues import cue_feats10
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
_v = Path("stage2/f1_distance_survey_variants.py").read_text(); exec(_v[_v.index("def sns_heuristic"):_v.index("SNSH = sns_heuristic()")])
F10 = cue_feats10(np.nan_to_num(hh), np.nan_to_num(bb), hok, bok, np.nan_to_num(z["pos"]), z["robot"][:, None])
CUE = np.hstack([F10[ee, ss], hok[ee, ss].mean(-1)[:, None], bok[ee, ss].mean(-1)[:, None]]).astype(np.float64)
bf = np.full(N, np.nan)
for i, (e, s_) in enumerate(zip(ee, ss)):
    ob = np.where(bok[e, s_])[0]
    if len(ob): j = ob[-1]; p_ = z["pos"][e, s_, j, :2]; r_ = z["robot"][e, j, :2]; bf[i] = np.cos(bb[e, s_, j] - np.arctan2(r_[1] - p_[1], r_[0] - p_[0]))
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
from ours import labels as _lab, estimator as _est
V3 = _lab.rule_v3_veto(rule, pspd, cosv, dist, bf); SNSH = sns_heuristic()
FCL = np.load(OUT.parent.parent / "v1_stage2_fc/stage2a/hybrid_fc_s0/human_latents_sns_native_all_filled.npy").astype(np.float64)
X = {"STARS": LAT["STARS"], "Hybrid": LAT["hybrid"], "Hybrid + visual cues": [np.hstack([L, CUE]) for L in LAT["hybrid"]], "Hybrid + HST forecast": [FCL]}
P = {n: [run_lr([x])[1] for x in xs] for n, xs in X.items()}
edges = np.array([0, 2, 3, 4, 5, 100]); b = np.digitize(dist, edges) - 1; NB = 5; names = ["0–2", "2–3", "3–4", "4–5", ">5"]; allm = np.ones(N, bool)
def f1m(p, m): tp = ((p == 1) & (y == 1) & m).sum(); fp = ((p == 1) & (y == 0) & m).sum(); fn = ((p == 0) & (y == 1) & m).sum(); return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan
res = {}
for n, ps in P.items():
    A = np.array([[f1m(p, b == i) for i in range(NB)] + [f1m(p, allm)] for p in ps]); res[n] = {"f1_per_seed": A.tolist(), "called": [int(p.sum()) for p in ps]}
    print(f"{n:24s} F1 {A[:, -1].mean():.3f}" + (f" ± {A[:, -1].std(ddof=1):.3f}" if len(ps) > 1 else "") + f" | bins {np.round(np.nanmean(A[:, :NB], 0), 3).tolist()} | called {res[n]['called']}")
REF = {"Heuristic rules (Ours v3)": (V3, ("k", ":", "x")), "Heuristic rules (SNS)": (SNSH, ("#7f7f7f", ":", "*"))}
for n, (p, _) in REF.items(): res[n] = {"f1": [f1m(p, b == i) for i in range(NB)] + [f1m(p, allm)], "called": int(p.sum())}; print(n, np.round(res[n]["f1"], 3).tolist(), "called", res[n]["called"])
sty = {"STARS": ("#1f77b4", "-", "o"), "Hybrid": ("#d62728", "-", "s"), "Hybrid + visual cues": ("#2ca02c", "-.", "^"), "Hybrid + HST forecast": ("#ff7f0e", "--", "D")}
npos = [int(((b == i) & (y == 1)).sum()) for i in range(NB)]; nn = [int((b == i).sum()) for i in range(NB)]
fig, ax = plt.subplots(2, 1, figsize=(9, 8.4), gridspec_kw={"height_ratios": [3, 1]}); xs = np.arange(NB + 1)
for k_, n in enumerate(X):
    A = np.array(res[n]["f1_per_seed"]); mu = np.nanmean(A, 0); off = (k_ - 1.5) * 0.05
    lab = f"{n}  F1 = {mu[-1]:.2f}" + (f" ± {A[:, -1].std(ddof=1):.2f}" if len(A) > 1 else " (seed 0)")
    ax[0].plot(xs[:NB] + off, mu[:NB], marker=sty[n][2], color=sty[n][0], ls=sty[n][1], ms=6, label=lab); ax[0].plot(NB + off, mu[-1], marker=sty[n][2], color=sty[n][0], ms=7)
    if len(A) > 1: ax[0].fill_between(xs[:NB] + off, np.nanmin(A[:, :NB], 0), np.nanmax(A[:, :NB], 0), color=sty[n][0], alpha=0.10, lw=0)
for n, (p, st) in REF.items():
    v = res[n]["f1"]; ax[0].plot(xs[:NB], v[:NB], color=st[0], ls=st[1], marker=st[2], ms=8, label=f"{n}  F1 = {v[-1]:.2f}"); ax[0].plot(NB, v[-1], color=st[0], marker=st[2], ms=9)
ax[0].axvline(NB - 0.5, color="#bbb", lw=0.8)
ax[0].set_xticks(xs); ax[0].set_xticklabels(names + ["all"]); ax[0].set_ylim(0, 1.0); ax[0].set_ylabel("F1 (avoid), survey labels"); ax[0].grid(alpha=.3); ax[0].legend(fontsize=8, loc="upper right")
ax[0].set_title("Trained AND tested on SURVEY labels (399 people, 64 avoid): 5-fold recording-grouped cross-validation\n"
                "survey-label LR (balanced), C and threshold from training recordings; heuristic rules applied directly (no learning)\n"
                "line = mean of encoder seeds 0–2, shaded = range; Hybrid + HST forecast seed 0 only", fontsize=9)
ax[1].bar(range(NB), nn, color="#ccc"); ax[1].bar(range(NB), npos, color="#d62728")
for i in range(NB): ax[1].text(i, nn[i], f"{npos[i]}/{nn[i]}", ha="center", va="bottom", fontsize=8)
ax[1].set_xticks(range(NB)); ax[1].set_xticklabels(names); ax[1].set_ylim(0, max(nn) * 1.25); ax[1].set_ylabel("people\n(red = avoid)"); ax[1].set_xlabel("person–robot distance at last frame of the labelled clip (m)")
plt.tight_layout(); plt.savefig("reports/f1_distance_survey_cv4.png", dpi=125)
json.dump({"bins": names, "avoid_per_bin": npos, "n_per_bin": nn, "res": res}, open("reports/f1_distance_survey_cv4.json", "w"), indent=1, default=float)
