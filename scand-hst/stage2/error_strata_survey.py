"""Where do the wrong avoid calls come from on the SURVEY labels? Person->robot avoid metrics split by how the person moves relative to the robot.
People: the 399 SocialNav-SUB survey people (sns_native_all_filled, 64 avoid = majority vote 'avoiding'). Classifier: survey-label LR exactly as
f1_distance_survey_variants.py (p2r_improve.run_lr: 5 recording-grouped folds, C by inner leave-one-recording-out, threshold from training
recordings, class_weight balanced). Models (encoder seeds 0-2 each, metrics averaged over seeds): STARS, Hybrid, Hybrid + visual cues
(cue_feats10 head/body yaw features + observed shares, as in the survey figure).
Groups from the survey window itself (robot frame of the first step, 20 rows over ~2.3 s; velocities from the rows in the last 0.8 s):
  approach  : closing speed toward robot > +0.2 m/s, away < -0.2 m/s, else level
  direction : person vs robot velocity cosine: standing (person speed < 0.3 m/s), same direction > 0.7, head-on < -0.7, crossing otherwise
  facing    : cos(body yaw - bearing person->robot) at the last step with a body observation: facing robot > 0.5, facing away < -0.5, sideways;
              no body observation = 'no body cue'
  closest approach: constant-velocity extrapolation of both, up to 4 s (for the false-alarm analysis)
Output reports/error_strata_survey.{png,csv,json}.
Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; SNS_DIR=sns_native_all_filled PYTHONPATH=src:stage2 python stage2/error_strata_survey.py"""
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
# ---- geometry of each survey person ----
N = len(meta); close = np.zeros(N); pspd = np.zeros(N); cosv = np.zeros(N); face = np.full(N, np.nan); cpa = np.zeros(N); dist = np.zeros(N)
for i, (e, s_) in enumerate(zip(ee, ss)):
    t = z["t_s"][e].astype(float); p = z["pos"][e, s_, :, :2].astype(float); r = z["robot"][e, :, :2].astype(float)
    k = int(np.where(t >= t[-1] - 0.8)[0][0]); dt = t[-1] - t[k]
    pv = (p[-1] - p[k]) / dt; rv = (r[-1] - r[k]) / dt; rel = p[-1] - r[-1]; relv = pv - rv; d = np.linalg.norm(rel)
    close[i] = -(rel @ relv) / (d + 1e-6); pspd[i] = np.linalg.norm(pv); cosv[i] = (pv @ rv) / (np.linalg.norm(pv) * np.linalg.norm(rv) + 1e-6); dist[i] = d
    tc = np.clip(-(rel @ relv) / (relv @ relv + 1e-9), 0, 4.0); cpa[i] = np.linalg.norm(rel + relv * tc)
    ob = np.where(bok[e, s_])[0]
    if len(ob):
        j = ob[-1]; brg = np.arctan2(r[j, 1] - p[j, 1], r[j, 0] - p[j, 0]); face[i] = np.cos(bb[e, s_, j] - brg)
GROUPS = {
    "approach": {"toward robot": close > 0.2, "level": (close >= -0.2) & (close <= 0.2), "away from robot": close < -0.2},
    "walking direction vs robot": {"standing": pspd < 0.3, "same direction": (pspd >= 0.3) & (cosv > 0.7), "crossing": (pspd >= 0.3) & (np.abs(cosv) <= 0.7), "head-on": (pspd >= 0.3) & (cosv < -0.7)},
    "body facing (camera, \u00b10.5)": {"facing robot": face > 0.5, "sideways": np.abs(face) <= 0.5, "facing away": face < -0.5, "no body cue": np.isnan(face)}}
X = {"STARS": LAT["STARS"], "Hybrid": LAT["hybrid"], "Hybrid + visual cues": [np.hstack([L, CUE]) for L in LAT["hybrid"]]}
P = {n: [run_lr([x])[1] for x in xs] for n, xs in X.items()}
def st_(pr, m):
    tp = int(((pr == 1) & (y == 1) & m).sum()); fp = int(((pr == 1) & (y == 0) & m).sum()); fn = int(((pr == 0) & (y == 1) & m).sum())
    return {"precision": tp / (tp + fp) if tp + fp else np.nan, "recall": tp / (tp + fn) if tp + fn else np.nan, "F1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan,
            "called": float(pr[m].mean()) if m.any() else np.nan, "FP": fp, "FN": fn, "TP": tp}
rows = []
ALL = {"all people": {"all": np.ones(N, bool)}}
for gname, gs in {**ALL, **GROUPS}.items():
    for lab, m in gs.items():
        for n, prs in P.items():
            S = [st_(pr, m) for pr in prs]
            rows.append({"grouping": gname, "group": lab, "model": n, "n": int(m.sum()), "true_avoid": int(y[m].sum()), "true_share": float(y[m].mean()) if m.any() else np.nan,
                         **{k: float(np.nanmean([s[k] for s in S])) for k in ("precision", "recall", "F1", "called", "FP", "FN", "TP")}})
T = pd.DataFrame(rows); T.to_csv(R0 / "error_strata_survey.csv", index=False) if "R0" in globals() else T.to_csv(Path(__file__).resolve().parents[1] / "reports/error_strata_survey.csv", index=False)
pd.set_option("display.width", 220); print(T.round(3).to_string(index=False))
# closest approach of false alarms / hits / misses (STARS seed 0)
pr0 = P["STARS"][0]; edges = [0, 1, 1.75, 2.5, 3.5, 5, 100]; lab = ["<1", "1-1.75", "1.75-2.5", "2.5-3.5", "3.5-5", ">5"]
CPA = {}
for k_, m in {"hit (avoid, called avoid)": (pr0 == 1) & (y == 1), "false alarm (not avoid, called avoid)": (pr0 == 1) & (y == 0), "miss (avoid, called not)": (pr0 == 0) & (y == 1), "correct not-avoid": (pr0 == 0) & (y == 0)}.items():
    h = np.histogram(cpa[m], edges)[0]; CPA[k_] = {"n": int(m.sum()), "share_per_bin": (h / max(m.sum(), 1)).tolist(), "median_dist": float(np.median(dist[m])) if m.any() else None, "median_closing": float(np.median(close[m])) if m.any() else None}
    print(f"{k_:40s} n={m.sum():3d}", " ".join(f"{l}:{v / max(m.sum(), 1):.2f}" for l, v in zip(lab, h)), f"| median dist {CPA[k_]['median_dist']}, closing {CPA[k_]['median_closing']}")
# ---- figure ----
C = {"STARS": "#1f77b4", "Hybrid": "#d62728", "Hybrid + visual cues": "#2ca02c"}
fig, ax = plt.subplots(len(GROUPS), 2, figsize=(14, 4.3 * len(GROUPS)), gridspec_kw={"width_ratios": [2.2, 1]})
for r_, (gname, gs) in enumerate(GROUPS.items()):
    labs = list(gs); x = np.arange(len(labs)); W = 0.09; mets = ("precision", "recall", "F1"); hatch = {"precision": "", "recall": "//", "F1": ".."}
    for mi_, met in enumerate(mets):
        for ni, n in enumerate(X):
            v = [T[(T.grouping == gname) & (T.group == l) & (T.model == n)][met].values[0] for l in labs]
            ax[r_, 0].bar(x + (mi_ * len(X) + ni - (len(mets) * len(X) - 1) / 2) * W, v, W, color=C[n], hatch=hatch[met], edgecolor="white", label=f"{n} {met}" if r_ == 0 else None)
    ax[r_, 0].set_xticks(x); ax[r_, 0].set_xticklabels([f"{l}\n{gs[l].sum()} people, {int(y[gs[l]].sum())} avoid" for l in labs], fontsize=8.5)
    ax[r_, 0].set_ylim(0, 1.05); ax[r_, 0].grid(axis="y", alpha=.3); ax[r_, 0].set_title(f"{gname}: precision (solid), recall (//), F1 (..)", fontsize=10)
    sel = lambda l, n, k: T[(T.grouping == gname) & (T.group == l) & (T.model == n)][k].values[0]
    ts = [y[gs[l]].mean() if gs[l].any() else 0 for l in labs]
    for ni, n in enumerate(X): ax[r_, 1].bar(x + (ni + 1) * 0.2 - 0.3, [sel(l, n, "called") for l in labs], 0.2, color=C[n], label=f"called avoid: {n}" if r_ == 0 else None)
    ax[r_, 1].bar(x - 0.3, ts, 0.2, color="#000", label="TRULY avoid" if r_ == 0 else None)
    for i, l in enumerate(labs): ax[r_, 1].text(i, max([ts[i]] + [sel(l, n, "called") for n in X]) + 0.03, f"FP {sel(l, 'STARS', 'FP'):.0f} / FN {sel(l, 'STARS', 'FN'):.0f}\n(STARS)", ha="center", fontsize=7.5)
    ax[r_, 1].set_xticks(x); ax[r_, 1].set_xticklabels(labs, fontsize=8.5); ax[r_, 1].set_ylim(0, 1.15); ax[r_, 1].grid(axis="y", alpha=.3); ax[r_, 1].set_title("share truly avoid (black) vs called avoid", fontsize=9)
ax[0, 0].legend(fontsize=7, ncol=3, loc="upper left"); ax[0, 1].legend(fontsize=7, loc="upper right")
fig.suptitle(f"Where do the wrong avoid calls come from? SURVEY labels (399 people, {int(y.sum())} avoid)\nsurvey-label LR, 5-fold recording-grouped CV, C and threshold from training recordings; encoder seeds 0-2 averaged; FP = false alarms, FN = misses", fontsize=10)
R = Path(__file__).resolve().parents[1] / "reports"; plt.tight_layout(rect=(0, 0, 1, 0.95)); plt.savefig(R / "error_strata_survey.png", dpi=120)
T.to_csv(R / "error_strata_survey.csv", index=False)
json.dump({"thresholds": {"closing_mps": 0.2, "standing_speed_mps": 0.3, "cos_direction": 0.7, "cos_facing": 0.5}, "rows": rows, "closest_approach_STARS_seed0": {"bins_m": lab, **CPA}}, open(R / "error_strata_survey.json", "w"), indent=1, default=float)
