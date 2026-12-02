"""Behaviour classifier on Multi-Transmotion latents (+ robot-relative features), STARS-labelled people (behaviour_windows.py).
Labels: robot-person = released STARS class (avoid/follow/overtake/yield/not consider); person-robot = rule-v2 avoid vs not (DERIVED from robot+person
positions, so robot features can solve it almost by construction; reported for comparison with the other chat's figure only).
Inputs compared (recording-grouped 5-fold CV, no recording in both train and test, class-balanced logistic regression, standardised):
  robot  = 14 robot-relative features of the last 2 s (distance, closing speed, CPA of constant-velocity extrapolation, bearing in the person's heading frame, speeds)
  MT-traj / MT-pose = 128-D fine-tuned MT latent (trajectory only / trajectory + HMR2 pose), observed inputs only; MT latent + robot.
Metrics: r2p 3 classes avoid/follow/not consider (balanced accuracy, macro-F1; chance 0.33) and avoid-vs-rest AUROC; p2r AUROC / F1.
Run: PYTHONPATH=src python -m scand_hst.mt.classify_behaviour
"""
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scand_hst.mt.build_windows_vit import BEST, OUT_DEFAULT

warnings.filterwarnings("ignore")
ROOT = BEST.parents[2] / "scand-hst"
GRID = np.arange(10) * 0.2


def robot_feats(tgt, rec, t0):
    F = np.zeros((len(tgt), 14), np.float32); od = {}
    for i in range(len(tgt)):
        r = int(rec[i])
        if r not in od: od[r] = np.load(BEST.parent / "v1_bulk" / f"rec{r}" / "odom.npz")["odom"]
        o = od[r]; t = o[:, 0] * 1e-9; tg = t0[i] * 1e-9 + GRID
        rb = np.stack([np.interp(tg, t, o[:, 1]), np.interp(tg, t, o[:, 2])], 1); p = tgt[i, :10]
        pv = (p[-1] - p[-5]) / 0.8; rv = (rb[-1] - rb[-5]) / 0.8; rel = p[-1] - rb[-1]; relv = pv - rv; d = np.linalg.norm(rel) + 1e-6
        tc = np.clip(-(rel @ relv) / (relv @ relv + 1e-9), 0, 4.0); cpa = np.linalg.norm(rel + relv * tc)
        h = np.arctan2(pv[1], pv[0]) if np.linalg.norm(pv) > 0.1 else 0.0; c, s = np.cos(-h), np.sin(-h)
        rl = np.array([c * (-rel[0]) - s * (-rel[1]), s * (-rel[0]) + c * (-rel[1])])  # robot position in person's heading frame
        F[i] = [d, np.linalg.norm(rel - 0) - np.linalg.norm(p[0] - rb[0]), -(rel @ relv) / d, cpa, tc, np.linalg.norm(pv), np.linalg.norm(rv), np.linalg.norm(relv), rl[0], rl[1],
                np.arctan2(rl[1], rl[0]), (rv @ pv) / (np.linalg.norm(rv) * np.linalg.norm(pv) + 1e-6), np.linalg.norm(p[-1] - p[0]), np.linalg.norm(rb[-1] - rb[0])]
    return F


def cv(X, y, g, model, proba_col=None):
    pred = np.zeros(len(y), int); P = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        m = model().fit(X[tr], y[tr]); pred[te] = m.predict(X[te])
        if proba_col is not None: P[te] = m.predict_proba(X[te])[:, list(m.classes_).index(proba_col)]
    return pred, P


def main():
    z = np.load(OUT_DEFAULT / "behaviour_windows.npz"); B = np.load(OUT_DEFAULT / "ft_eval" / "behaviour_latents.npz")
    yr, yp, g = B["yr"], B["yp"], z["rec"]
    R = robot_feats(z["target"], z["rec"], z["t0_ns"])
    X = {"robot only": R, "MT-traj latent": B["lat0"], "MT-pose latent": B["lat1"], "MT-traj + robot": np.hstack([B["lat0"], R]), "MT-pose + robot": np.hstack([B["lat1"], R])}
    LR = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", C=0.3))
    GB = lambda: HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_depth=4, class_weight="balanced", random_state=0)
    m3 = np.isin(yr, [0, 1, 4]); out = {"n": int(len(yr)), "n_r2p_3class": int(m3.sum()), "classes_r2p": {k: int((yr == i).sum()) for i, k in enumerate(["avoid", "follow", "overtake", "yield", "not consider"])},
                                       "p2r_avoid": int((yp == 0).sum()), "results": {}}
    print(f"{'input':18s} {'clf':3s} | r2p3 bal.acc  macroF1 | avoid-vs-rest AUROC | p2r(rule-v2) AUROC  F1(avoid)")
    for name, x in X.items():
        for cn, clf in (("LR", LR), ("GB", GB)):
            pr, _ = cv(x[m3], yr[m3], g[m3], clf); _, pa = cv(x, (yr == 0).astype(int), g, clf, 1)
            pp, pq = cv(x, (yp == 0).astype(int), g, clf, 1)
            r = dict(r2p_bal_acc=balanced_accuracy_score(yr[m3], pr), r2p_macroF1=f1_score(yr[m3], pr, average="macro"), r2p_avoid_auroc=roc_auc_score(yr == 0, pa),
                     p2r_auroc=roc_auc_score(yp == 0, pq), p2r_f1_avoid=f1_score(yp == 0, pp == 1))
            out["results"][f"{name} | {cn}"] = {k: float(v) for k, v in r.items()}
            print(f"{name:18s} {cn:3s} | {r['r2p_bal_acc']:.3f}        {r['r2p_macroF1']:.3f}   | {r['r2p_avoid_auroc']:.3f}               | {r['p2r_auroc']:.3f}              {r['p2r_f1_avoid']:.3f}", flush=True)
    # final model (fit on all people) for the best latent+robot configuration, saved for reuse
    mdl = LR().fit(X["MT-pose + robot"][m3], yr[m3]); (ROOT / "models" / "mt_behaviour").mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": mdl, "inputs": "MT-pose latent(128) + robot feats(14)", "classes": [0, 1, 4]}, ROOT / "models" / "mt_behaviour" / "r2p_lr_pose_robot.joblib")
    (OUT_DEFAULT / "ft_eval" / "behaviour_classifier.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
