"""A better person->robot avoid heuristic for the SURVEY labels, built from the motion / facing scenario features (error_strata_survey.py analysis).
People: 399 SocialNav-SUB survey people (64 avoid, majority vote). Every candidate is scored with the survey CV of p2r_improve (5 folds grouped by
recording, the same FOLDS); anything tuned (thresholds, tree) is fitted on the training recordings of each fold only.
Features (observed window only; robot frame of the first step; velocities from the last 0.8 s): closest approach of a constant-velocity extrapolation
(<= 4 s) cpa, current distance dist, closing speed close, person speed pspd, cosine person vs robot velocity cosv, camera body facing cosine
face = cos(body yaw - bearing to robot) at the last body observation (missing -> 0 = unknown), head facing likewise.
Candidates:
  rule-v2                      : the existing heuristic (reference; no fitting)
  rule-v2 + vetoes             : rule-v2, but never avoid when facing away (face < -0.7) or walking the robot's way (pspd >= 0.3 and cosv > 0.7); no fitting
  scenario rule (tuned)        : avoid iff cpa < A and close > B and face > C and not walking the robot's way; A, B, C by grid search on training-fold F1
  decision tree depth 2 / 3    : sklearn tree on [cpa, dist, close, pspd, cosv, face, head], class_weight balanced, fitted per fold
Also printed: the tree / rule fitted on ALL 399 people (for reading only; its scores are the CV ones). Output reports/scenario_heuristic.{json,png}.
Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; SNS_DIR=sns_native_all_filled PYTHONPATH=src:stage2 python stage2/scenario_heuristic.py"""
import json, itertools
from pathlib import Path
src = (Path(__file__).parent / "p2r_improve.py").read_text(); head = src[: src.index("res = {}")]
ns = {"__file__": str(Path(__file__).parent / "p2r_improve.py")}; exec(compile(head, "p2r_improve_head", "exec"), ns); globals().update(ns)
from sklearn.tree import DecisionTreeClassifier, export_text
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ee, ss = meta.episode.values, meta.slot.values
cz = np.load(OUT / "sns_native_all_filled/cues.npz"); hh, bb = cz["head"], cz["body"]; hok, bok = np.isfinite(hh), np.isfinite(bb)
N = len(meta); F = np.zeros((N, 7))
for i, (e, s_) in enumerate(zip(ee, ss)):
    t = z["t_s"][e].astype(float); p = z["pos"][e, s_, :, :2].astype(float); r = z["robot"][e, :, :2].astype(float)
    k = int(np.where(t >= t[-1] - 0.8)[0][0]); dt = t[-1] - t[k]; pv = (p[-1] - p[k]) / dt; rv = (r[-1] - r[k]) / dt; rel = p[-1] - r[-1]; relv = pv - rv; d = np.linalg.norm(rel)
    tc = np.clip(-(rel @ relv) / (relv @ relv + 1e-9), 0, 4.0)
    fc = []
    for ang, okk in ((bb, bok), (hh, hok)):
        ob = np.where(okk[e, s_])[0]
        if len(ob): j = ob[-1]; fc.append(np.cos(ang[e, s_, j] - np.arctan2(r[j, 1] - p[j, 1], r[j, 0] - p[j, 0])))
        else: fc.append(0.0)
    F[i] = [np.linalg.norm(rel + relv * tc), d, -(rel @ relv) / (d + 1e-6), np.linalg.norm(pv), (pv @ rv) / (np.linalg.norm(pv) * np.linalg.norm(rv) + 1e-6), fc[0], fc[1]]
FN = ["cpa", "dist", "close", "pspd", "cosv", "face", "head"]; cpa, dist, close, pspd, cosv, face, headf = F.T
sameway = (pspd >= 0.3) & (cosv > 0.7)
def scores(pred):
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    ci = np.percentile([f1(y[i], pred[i]) for i in BI], [2.5, 97.5])
    return {"F1": float(f1(y, pred)), "ci": [float(c) for c in ci], "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1), "called": int(pred.sum()), "tp": tp, "fp": fp, "fn": fn}
res = {}
res["rule-v2"] = scores(rule.astype(int))
veto = rule.astype(bool) & ~(face < -0.7) & ~sameway; res["rule-v2 + vetoes (facing away, same direction)"] = scores(veto.astype(int))
GA, GB, GC = [1.0, 1.5, 1.75, 2.0, 2.5, 3.0], [0.0, 0.2, 0.4, 0.6, 0.8], [-1.0, -0.7, -0.3, 0.0, 0.3]
def srule(A, B, C, m=slice(None)): return ((cpa < A) & (close > B) & (face > C) & ~sameway)[m].astype(int)
pred = np.zeros(N, int); chosen = []
for tr, te in FOLDS:
    best = max(itertools.product(GA, GB, GC), key=lambda abc: (f1(y[tr], srule(*abc, tr)), -abc[0]))
    pred[te] = srule(*best, te); chosen.append(best)
res["scenario rule (thresholds tuned per fold)"] = scores(pred); res["scenario rule (thresholds tuned per fold)"]["thresholds_per_fold"] = chosen
for dep in (2, 3):
    pred = np.zeros(N, int)
    for tr, te in FOLDS:
        m = DecisionTreeClassifier(max_depth=dep, class_weight="balanced", min_samples_leaf=10, random_state=0).fit(F[tr], y[tr]); pred[te] = m.predict(F[te])
    res[f"decision tree depth {dep}"] = scores(pred)
rg = np.random.default_rng(0); flips = rg.random((2000, N)) < 0.5; res["coin flip"] = {"F1": float(np.mean([f1(y, f_.astype(int)) for f_ in flips]))}
for n, v in res.items():
    print(f"{n:48s} F1 {v['F1']:.3f}" + (f" [{v['ci'][0]:.2f},{v['ci'][1]:.2f}]  P {v['precision']:.2f} R {v['recall']:.2f}  called {v['called']} (tp {v['tp']} fp {v['fp']} fn {v['fn']})" if "ci" in v else ""))
best_all = max(itertools.product(GA, GB, GC), key=lambda abc: (f1(y, srule(*abc)), -abc[0])); print("scenario rule fitted on all 399 (reading only):", dict(zip("ABC", best_all)), "| per-fold choices:", chosen)
tree_all = DecisionTreeClassifier(max_depth=2, class_weight="balanced", min_samples_leaf=10, random_state=0).fit(F, y); txt = export_text(tree_all, feature_names=FN); print(txt)
R = Path(__file__).resolve().parents[1] / "reports"
json.dump({"features": FN, "results": res, "scenario_rule_all_people": dict(zip("ABC", best_all)), "tree_depth2_all_people": txt}, open(R / "scenario_heuristic.json", "w"), indent=1, default=float)
names = [n for n in res if n != "coin flip"]; fig, ax = plt.subplots(figsize=(10, 4.8)); x = np.arange(len(names))
ax.bar(x, [res[n]["F1"] for n in names], color=["#777"] + ["#1f77b4"] * (len(names) - 1)); ax.errorbar(x, [res[n]["F1"] for n in names], yerr=np.array([[res[n]["F1"] - res[n]["ci"][0], res[n]["ci"][1] - res[n]["F1"]] for n in names]).T, fmt="none", color="k", capsize=3)
for i, n in enumerate(names): ax.text(i, res[n]["ci"][1] + 0.02, f"F1 {res[n]['F1']:.2f}\nP {res[n]['precision']:.2f} R {res[n]['recall']:.2f}\ncalled {res[n]['called']}", ha="center", fontsize=8)
ax.axhline(res["coin flip"]["F1"], color="k", ls=":", lw=1); ax.text(len(names) - 0.5, res["coin flip"]["F1"] + 0.01, f"coin flip {res['coin flip']['F1']:.2f}", ha="right", fontsize=8)
ax.axhline(0.43, color="#d62728", ls="--", lw=1); ax.text(len(names) - 0.5, 0.44, "STARS survey-label LR 0.43", ha="right", fontsize=8, color="#d62728")
ax.set_xticks(x); ax.set_xticklabels([n.replace(" (", "\n(") for n in names], fontsize=8); ax.set_ylim(0, 1); ax.set_ylabel("F1 (avoid), survey labels")
ax.set_title(f"Scenario-based heuristics vs rule-v2 on the SURVEY labels (399 people, {int(y.sum())} avoid)\n5-fold recording-grouped CV; tuned parts fitted on training recordings only; error bars = clip-bootstrap 95% CI", fontsize=9.5)
plt.tight_layout(); plt.savefig(R / "scenario_heuristic.png", dpi=130)
