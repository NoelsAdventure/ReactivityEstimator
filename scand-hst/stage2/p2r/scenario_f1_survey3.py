"""Survey avoid count and F1 (avoid) per scenario for three estimators, on the 399 SocialNav-SUB survey people (64 avoid):
  Heuristic rules (Ours v3)            = rule-v3 + veto applied directly (no learning)
  Hybrid + visual cues, trained on Ours v3 = LR (C=0.3, balanced) on hybrid_release_m latent + 12 camera cue features, fitted on the 3,672 heuristic people
                                         with rule-v3 + veto labels, threshold from survey training folds (as v3veto_transfer_survey.py); seeds 0-2 mean
  Hybrid + visual cues, survey CV       = survey-label LR (p2r_improve.run_lr: 5 recording-grouped folds, C and threshold from training recordings) on the
                                         hybrid latent + cue_feats10 + observed shares; seeds 0-2 mean
Scenarios (survey window, robot frame of the first step, velocities from the last 0.8 s; as error_strata_survey.py): approach (closing speed > +0.2 m/s
toward, < -0.2 away, else level), walking direction (standing < 0.3 m/s; same direction cos > 0.7; head-on cos < -0.7; crossing otherwise), body facing
(BlazePose body yaw vs bearing to the robot at the last body observation: > 0.5 facing, < -0.5 away, sideways, none = no body cue), bearing of the person
from the robot heading at the last frame. Output reports/scenario_f1_survey3.{png,json}.
Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; SNS_DIR=sns_native_all_filled PYTHONPATH=src:stage2 python stage2/p2r/scenario_f1_survey3.py"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
from pathlib import Path
_t = Path("stage2/v3veto_transfer_survey.py").read_text(); exec(_t.split("res = {}")[0])
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
from ours.cues import cue_feats10
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
from ours import labels as _lab, estimator as _est
V3 = _lab.rule_v3_veto(rule, pspd, cosv, dist, bf)
PH = []
for k in range(3):
    Xw = np.hstack([ldw("hybrid_release_m", k), CUEW]); Xs = np.hstack([np.load(OUT / f"hybrid_release_m_s{k}" / "human_latents_sns_native_all_filled.npy"), CUES])
    sc = _est.make_classifier().fit(Xw, yv3).predict_proba(Xs)[:, 1]; PH.append(run_fixed(sc)[1].astype(int))
F10 = cue_feats10(np.nan_to_num(hh), np.nan_to_num(bb), hok, bok, np.nan_to_num(z["pos"]), z["robot"][:, None])
CUE10 = np.hstack([F10[ee, ss], hok[ee, ss].mean(-1)[:, None], bok[ee, ss].mean(-1)[:, None]]).astype(np.float64)

brg = np.zeros(N)
for i, (e, s_) in enumerate(zip(ee, ss)):
    r = z["robot"][e, -1]; d = z["pos"][e, s_, -1, :2] - r[:2]; h = r[2]; brg[i] = abs(np.degrees(np.arctan2(-np.sin(h) * d[0] + np.cos(h) * d[1], np.cos(h) * d[0] + np.sin(h) * d[1])))
walk = pspd >= 0.3
GROUPS = {"approach": {"toward robot": close > 0.2, "level": np.abs(close) <= 0.2, "away from robot": close < -0.2},
          "walking direction": {"standing": ~walk, "same direction": walk & (cosv > 0.7), "crossing": walk & (np.abs(cosv) <= 0.7), "head-on": walk & (cosv < -0.7)},
          "body facing (±0.5)": {"facing robot": bf > 0.5, "sideways": np.abs(bf) <= 0.5, "facing away": bf < -0.5, "no body cue": np.isnan(bf)}}
def f1m(p, m): tp = ((p == 1) & (y == 1) & m).sum(); fp = ((p == 1) & (y == 0) & m).sum(); fn = ((p == 0) & (y == 1) & m).sum(); return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan
EST = {"Heuristic rules (Ours)": [V3], "Hybrid + visual cues": PH}
COL = {"Heuristic rules (Ours)": "#222222", "Hybrid + visual cues": "#2ca02c"}
allm = np.ones(N, bool); res = {n: f"F1 all = {np.mean([f1m(p, allm) for p in ps]):.2f}" + (f" ± {np.std([f1m(p, allm) for p in ps], ddof=1):.2f}" if len(ps) > 1 else "") for n, ps in EST.items()}; print(res)
fig, ax = plt.subplots(2, 3, figsize=(17, 8.5), gridspec_kw={"height_ratios": [2.4, 1], "width_ratios": [3, 4, 4]}); out = {}
for c_, (gname, gs) in enumerate(GROUPS.items()):
    labs = list(gs); x = np.arange(len(labs)); W = 0.36; out[gname] = {}
    for k_, (n, ps) in enumerate(EST.items()):
        v = [np.nanmean([f1m(p, gs[l]) for p in ps]) for l in labs]; sd = [np.nanstd([f1m(p, gs[l]) for p in ps]) for l in labs]
        ax[0, c_].bar(x + (k_ - 0.5) * W, np.nan_to_num(v), W, yerr=sd if len(ps) > 1 else None, capsize=2, color=COL[n], label=f"{n}  ({res[n]})")
        for xi, vi in zip(x + (k_ - 0.5) * W, v): ax[0, c_].text(xi, (0 if np.isnan(vi) else vi) + 0.02, "–" if np.isnan(vi) else f"{vi:.2f}", ha="center", fontsize=7)
        out[gname][n] = dict(zip(labs, [float(a) for a in v]))
    ax[0, c_].set_xticks(x); ax[0, c_].set_xticklabels(labs, fontsize=8.5); ax[0, c_].set_ylim(0, 1.05); ax[0, c_].grid(axis="y", alpha=.3); ax[0, c_].set_title(gname, fontsize=10)
    npos = [int((gs[l] & (y == 1)).sum()) for l in labs]; nn = [int(gs[l].sum()) for l in labs]; out[gname]["survey_avoid"] = dict(zip(labs, npos)); out[gname]["people"] = dict(zip(labs, nn))
    ax[1, c_].bar(x, nn, color="#ccc", label="people"); ax[1, c_].bar(x, npos, color="#d62728", label="survey avoid")
    for i in range(len(labs)): ax[1, c_].text(i, nn[i], f"{npos[i]}/{nn[i]} = {npos[i] / max(nn[i], 1):.0%}", ha="center", va="bottom", fontsize=8)
    ax[1, c_].set_xticks(x); ax[1, c_].set_xticklabels(labs, fontsize=8.5); ax[1, c_].set_ylim(0, max(nn) * 1.3)
ax[0, 0].set_ylabel("F1 (avoid), survey labels"); ax[1, 0].set_ylabel("people\n(red = survey avoid)"); ax[1, 0].legend(fontsize=8, loc="center right")
h_, l_ = ax[0, 0].get_legend_handles_labels(); fig.legend(h_, l_, loc="upper center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, 0.955))
fig.suptitle("Survey avoid and F1 (avoid) by scenario: 399 survey people, 64 avoid\nHybrid + visual cues trained on rule-v3 + veto (Ours) labels of 3,672 heuristic people, threshold from survey training folds, mean of encoder seeds 0–2 (whiskers = sd); '–' = no avoid and no avoid call", fontsize=11)
plt.tight_layout(rect=(0, 0, 1, 0.92)); plt.savefig("reports/scenario_f1_survey2.png", dpi=115)
json.dump({"overall": res, "groups": out}, open("reports/scenario_f1_survey2.json", "w"), indent=1, default=float)
