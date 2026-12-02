"""Like-for-like behaviour classification table: STARS, hybrid and Multi-Transmotion latents (+ robot features, + camera cues) on the SAME people.
People = STARS-labelled verified/probable matches mapped to a ViTDet track AND present in the stage-2 train+dev nodes (the only nodes with STARS/hybrid latents).
Identical protocol for every row: standardised, class-balanced logistic regression (C=0.3), recording-grouped 5-fold CV.
r2p = robot-person STARS class (avoid / follow / not consider; overtake & yield too rare), p2r = rule-v2 avoid vs not (derived from robot+person positions).
Camera cues = HMR2 body / head heading (odom frame = yaw + robot heading) relative to the direction person->robot (cos, sin; last frame and 2 s mean) and
body-vs-head and body-vs-walking differences (12 features); verified: body_yaw + rob_a aligns with walking direction (cos 0.6-0.7).
Run: PYTHONPATH=src python -m scand_hst.mt.classify_table
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scand_hst.mt.build_windows_vit import OUT_DEFAULT
from scand_hst.mt.classify_behaviour import GRID, robot_feats
from scand_hst.mt.retrack_vitdet import OUT as TRK

warnings.filterwarnings("ignore")
ROOT = OUT_DEFAULT.parents[2] / "scand-hst"
sys.path.insert(0, str(ROOT / "stage2"))


def circ_interp(tg, t, a):
    return np.arctan2(np.interp(tg, t, np.sin(a)), np.interp(tg, t, np.cos(a)))


def camera_feats(meta, z):
    F = np.zeros((len(meta), 12), np.float32); cache = {}
    for i, (rec, trk, t0, tgt) in enumerate(zip(z["rec"], z["track"], z["t0_ns"], z["target"])):
        key = (int(rec))
        if key not in cache:
            d = pd.read_parquet(TRK / f"rec{rec}" / "tracks.parquet").sort_values(["vtrack", "t_ns"]); cache[key] = {k: g for k, g in d.groupby("vtrack")}
        g = cache[key][int(trk)]; t = g.t_ns.values * 1e-9; tg = t0 * 1e-9 + GRID
        by = circ_interp(tg, t, np.nan_to_num(g.body_yaw.values) + g.rob_a.values); hy = circ_interp(tg, t, np.nan_to_num(g.head_yaw.values) + g.rob_a.values)
        px, py = tgt[:10, 0], tgt[:10, 1]; rx, ry = np.interp(tg, t, g.rob_x.values), np.interp(tg, t, g.rob_y.values)
        brg = np.arctan2(ry - py, rx - px); walk = np.arctan2(py[-1] - py[-5], px[-1] - px[-5])
        rel = [by - brg, hy - brg]
        F[i] = [np.cos(rel[0][-1]), np.sin(rel[0][-1]), np.cos(rel[1][-1]), np.sin(rel[1][-1]), np.cos(rel[0]).mean(), np.sin(rel[0]).mean(), np.cos(rel[1]).mean(), np.sin(rel[1]).mean(),
                np.cos(by[-1] - hy[-1]), np.sin(by[-1] - hy[-1]), np.cos(by[-1] - walk), np.sin(by[-1] - walk)]
    return F


def cv(X, y, g, proba=False):
    pred = np.zeros(len(y), int); P = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", C=0.3)).fit(X[tr], y[tr]); pred[te] = m.predict(X[te])
        if proba: P[te] = m.predict_proba(X[te])[:, 1]
    return pred, P


def main():
    from common import OUT, load_store, split_indices, target_nodes
    z = np.load(OUT_DEFAULT / "behaviour_windows.npz"); meta = pd.read_parquet(OUT_DEFAULT / "behaviour_meta.parquet"); B = np.load(OUT_DEFAULT / "ft_eval" / "behaviour_latents.npz")
    st = load_store(); sp = split_indices(st); er, sl = [], []
    for k in ("train", "dev"):
        r, p, _ = target_nodes(st, sp[k]); er += list(r); sl += list(p)
    key = {(st["episode"][r], int(st["person_id"][r, p])): i for i, (r, p) in enumerate(zip(er, sl))}
    mi = np.array([key.get((e, int(p)), -1) for e, p in zip(meta.episode, meta.person)]); ok = mi >= 0
    R = robot_feats(z["target"], z["rec"], z["t0_ns"]); C = camera_feats(meta, z)
    yr, yp, g = B["yr"][ok], B["yp"][ok], z["rec"][ok]
    lat = {r: np.vstack([np.load(OUT / r / "latents.npz")[s] for s in ("train", "dev")])[mi[ok]] for r in ("stars_release_m_s0", "hybrid_release_m_s0")}
    R, C, l0, l1 = R[ok], C[ok], B["lat0"][ok], B["lat1"][ok]
    rows = {"STARS (retrained, robot in graph)": lat["stars_release_m_s0"], "Hybrid (STARS + cues)": lat["hybrid_release_m_s0"], "Robot-relative features": R, "Camera cues (body/head heading)": C,
            "Robot + camera cues": np.hstack([R, C]), "MT-traj latent": l0, "MT-pose latent": l1, "MT-traj + robot": np.hstack([l0, R]), "MT-pose + robot": np.hstack([l1, R]),
            "MT-pose + robot + camera cues": np.hstack([l1, R, C])}
    m3 = np.isin(yr, [0, 1, 4]); res = {"n_people": int(ok.sum()), "n_r2p3": int(m3.sum()), "p2r_avoid": int((yp == 0).sum())}
    lines = ["| input | r2p bal.acc (3 cls, chance .33) | r2p macro-F1 | r2p avoid AUROC | p2r AUROC | p2r F1 (avoid) |", "|---|---|---|---|---|---|"]
    for n, x in rows.items():
        pr, _ = cv(x[m3], yr[m3], g[m3]); _, pa = cv(x, (yr == 0).astype(int), g, True); pp, pq = cv(x, (yp == 0).astype(int), g, True)
        r = dict(r2p_bal_acc=balanced_accuracy_score(yr[m3], pr), r2p_macroF1=f1_score(yr[m3], pr, average="macro"), r2p_avoid_auroc=roc_auc_score(yr == 0, pa),
                 p2r_auroc=roc_auc_score(yp == 0, pq), p2r_f1=f1_score(yp == 0, pp == 1))
        res[n] = {k: float(v) for k, v in r.items()}
        lines.append(f"| {n} | {r['r2p_bal_acc']:.3f} | {r['r2p_macroF1']:.3f} | {r['r2p_avoid_auroc']:.3f} | {r['p2r_auroc']:.3f} | {r['p2r_f1']:.3f} |")
        print(lines[-1], flush=True)
    (OUT_DEFAULT / "ft_eval" / "behaviour_table.json").write_text(json.dumps(res, indent=1)); (ROOT / "reports" / "mt_behaviour_table.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
