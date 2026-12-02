"""Does 'is the person facing the robot' (head / body yaw relative to the bearing to the robot) predict the HUMAN avoid label?  399 survey people, person -> robot.
Step 1 (no model): AUROC and Spearman of the facing features alone against the human avoid label / vote share, with a clip bootstrap, plus sanity checks (body yaw vs walking heading) and the geometry baselines on the same people.
Step 2 (learning, survey labels, 5-fold recording-grouped CV, thresholds and C from training recordings only; same machinery as p2r_improve.py): geometry / latent / P3 score with and without the cue features, and with SHUFFLED cues as a control.
Usage: SNS_DIR=sns_native_all_filled PYTHONPATH=src:stage2 CUDA_VISIBLE_DEVICES=1 python stage2/p2r_facing.py (venv scand-hst). Output reports/p2r_facing.json"""
import os, sys, json
from pathlib import Path
src = (Path(__file__).parent / "p2r_improve.py").read_text(); head = src[: src.index("res = {}")]; ns = {"__file__": str(Path(__file__).parent / "p2r_improve.py")}; exec(compile(head, "p2r_improve_head", "exec"), ns); globals().update(ns)
from scipy.stats import spearmanr
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
from ours.cues import cue_feats10
cz = np.load(OUT / "sns_native_all_filled/cues.npz"); h, b = cz["head"], cz["body"]; hok, bok = np.isfinite(h), np.isfinite(b)
F10 = cue_feats10(np.nan_to_num(h), np.nan_to_num(b), hok, bok, np.nan_to_num(z["pos"]), z["robot"][:, None]); ee, ss = meta.episode.values, meta.slot.values
C10 = F10[ee, ss]; hshare = hok[ee, ss].mean(-1); bshare = bok[ee, ss].mean(-1); has_h = hshare > 0; has_b = bshare > 0
CUE = np.hstack([C10, hshare[:, None], bshare[:, None]]).astype(np.float64)
print("people", len(y), "avoid", int(y.sum()), "| with head cue", int(has_h.sum()), "with body cue", int(has_b.sum()), "| avoid with head cue", int((y[has_h]).sum()))
out = {"n": int(len(y)), "n_avoid": int(y.sum()), "n_head": int(has_h.sum()), "n_body": int(has_b.sum())}
# sanity: walking people should have body yaw close to their heading (cos > 0 means the yaw convention points the way the body faces)
mv = np.hypot(*(z["pos"][ee, ss, -1, :2] - z["pos"][ee, ss, 0, :2]).T) > 1.0
print("sanity: moving people with body cue", int((mv & has_b).sum()), "median mean-cos(body - walking heading) =", float(np.median(C10[mv & has_b, 0])), " head:", float(np.median(C10[mv & has_h, 2])))
out["sanity_body_vs_heading_cos_median"] = float(np.median(C10[mv & has_b, 0]))
def boot_auc(score, mask):
    yy, sc, cl = y[mask], score[mask], clips[mask]; ucl = np.unique(cl); rg = np.random.default_rng(0); ix = [np.where(cl == c)[0] for c in ucl]; bs = []
    for _ in range(500):
        s_ = np.concatenate([ix[i] for i in rg.integers(0, len(ucl), len(ucl))])
        if yy[s_].min() != yy[s_].max(): bs.append(roc_auc_score(yy[s_], sc[s_]))
    return float(roc_auc_score(yy, sc)), [float(v) for v in np.percentile(bs, [2.5, 97.5])]
print("\n== STEP 1: single feature -> human avoid label (AUROC; 0.5 = no signal; sign flipped so >0.5 means 'higher = more avoid' unless noted)")
feats = {"head faces robot: cos(head - bearing to robot)": (C10[:, 6], has_h), "body faces robot: cos(body - bearing to robot)": (C10[:, 8], has_b), "head - body (turned head): cos": (C10[:, 4], has_h & has_b),
         "body vs walking heading: cos": (C10[:, 0], has_b), "closing speed (geometry, 10 steps)": (G[:, 2], np.ones(len(y), bool)), "closest approach (geometry, 10 steps; smaller=avoid)": (-G[:, 0], np.ones(len(y), bool)), "rule-v2": (rule.astype(float), np.ones(len(y), bool))}
s1 = {}
for nm, (v, m) in feats.items():
    a, ci = boot_auc(v, m); rho = spearmanr(v[m], pa0[m])[0]; s1[nm] = dict(n=int(m.sum()), n_avoid=int(y[m].sum()), auroc=a, ci=ci, spearman_vote=float(rho)); print(f"{nm:58s} n={int(m.sum()):3d} avoid={int(y[m].sum()):2d}  AUROC {a:.3f} [{ci[0]:.2f},{ci[1]:.2f}]  Spearman vs vote share {rho:+.2f}")
out["step1"] = s1
# facing the robot AND closing: does facing add to geometry on the people who have a head cue?
print("\n== STEP 1b: on people WITH a head cue, does facing add to geometry? (5-fold recording-grouped CV, plain LR, AUROC)")
from sklearn.model_selection import GroupKFold
def cv_auc(X, mask):
    idx = np.where(mask)[0]; Xm, ym, gm = X[idx], y[idx], rec[idx]; o = np.zeros(len(idx))
    for a, bb in GroupKFold(5).split(Xm, ym, gm): o[bb] = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced")).fit(Xm[a], ym[a]).predict_proba(Xm[bb])[:, 1]
    return float(roc_auc_score(ym, o))
rg = np.random.default_rng(1); shuf = CUE.copy(); idh = np.where(has_h)[0]; shuf[idh] = CUE[rg.permutation(idh)]
s1b = {"geometry": cv_auc(G, has_h), "cues only": cv_auc(CUE, has_h), "geometry + cues": cv_auc(np.hstack([G, CUE]), has_h), "geometry + SHUFFLED cues": cv_auc(np.hstack([G, shuf]), has_h)}
for k, v in s1b.items(): print(f"  {k:28s} AUROC {v:.3f}")
out["step1b"] = s1b
print("\n== STEP 2: survey-label learners (F1 at a threshold chosen on training recordings; AUROC; clip-bootstrap CI), all 399 people (people without a cue get zeros + observed share 0)")
res = {}
res["rule-v2 (no learning)"] = report("rule-v2 (no learning)", rule.astype(float), rule)
res["geometry"] = report("geometry", *run_lr([G]))
res["cues only"] = report("cues only", *run_lr([CUE]))
res["geometry + cues"] = report("geometry + cues", *run_lr([np.hstack([G, CUE])]))
res["geometry + SHUFFLED cues"] = report("geometry + SHUFFLED cues (control)", *run_lr([np.hstack([G, shuf])]))
for nm in ("hybrid", "STARS"):
    res[f"latent {nm}"] = report(f"latent {nm}", *run_lr(LAT[nm]))
    res[f"latent {nm} + cues"] = report(f"latent {nm} + cues", *run_lr([np.hstack([L, CUE]) for L in LAT[nm]]))
    res[f"latent {nm} + geometry + cues"] = report(f"latent {nm} + geometry + cues", *run_lr([np.hstack([L, G, CUE]) for L in LAT[nm]]))
    res[f"P3 {nm} + geometry + cues"] = report(f"P3 {nm} score + geometry + cues", *run_lr([np.hstack([Pn[nm][:, None], G, CUE])]))
out["step2"] = res; (Path(__file__).resolve().parents[1] / "reports/p2r_facing.json").write_text(json.dumps(out, indent=1)); print("done")
