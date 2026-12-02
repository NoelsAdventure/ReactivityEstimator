"""Transfer test: classifiers trained on HEURISTIC labels (rule-v3 + veto, or rule-v2) of the 3,672 camera-matched STARS people, scored on the 399 SURVEY people.
No survey label is used for training. Train features: Hybrid (or STARS) frozen latent [+ 12 camera cue features, classify_table.camera_feats]. Survey features: the
survey latent [+ the SAME 12 features computed from the survey head/body yaw (cues.npz) and positions: body/head yaw minus bearing to the robot at the last frame and
averaged over the clip, body minus head and body minus walking direction at the last frame, each as cos/sin]. Classifier = standardised LR (C=0.3, balanced),
fitted on all 3,672 people. Survey scores: AUROC, AP; F1 at (a) threshold 0.5 and (b) a threshold chosen on the survey training recordings of each fold
(p2r_improve.run_fixed); each also after the hard veto (facing away cos < -0.5 or no body cue, or walking the robot's way). Encoder seeds 0-2.
Output reports/v3veto_transfer_survey.json. Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; SNS_DIR=sns_native_all_filled PYTHONPATH=src:stage2 python stage2/v3veto_transfer_survey.py"""
import json, re
from pathlib import Path
_s = Path("stage2/scenario_heuristic.py").read_text(); exec(_s.split("GA, GB, GC")[0].replace("Path(__file__)", 'Path("stage2/scenario_heuristic.py").resolve()'))
bf = np.full(N, np.nan)
for i, (e, s_) in enumerate(zip(ee, ss)):
    ob = np.where(bok[e, s_])[0]
    if len(ob): j = ob[-1]; p_ = z["pos"][e, s_, j, :2]; r_ = z["robot"][e, j, :2]; bf[i] = np.cos(bb[e, s_, j] - np.arctan2(r_[1] - p_[1], r_[0] - p_[0]))
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
# ---- heuristic training set: 3,672 people, labels rule-v2 and rule-v3 + veto, camera cue features ----
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
from ours import cues as _cues, labels as _lab, estimator as _est
import numpy as _np, pandas as _pd
from scand_hst.mt import classify_table as ct
from scand_hst.mt.build_windows_vit import OUT_DEFAULT
from scand_hst.mt.classify_behaviour import robot_feats
from scand_hst.mt.retrack_vitdet import OUT as TRK
from common import load_store as _ls, split_indices as _si, target_nodes as _tn
zw = _np.load(OUT_DEFAULT / "behaviour_windows.npz"); mw = _pd.read_parquet(OUT_DEFAULT / "behaviour_meta.parquet"); Bl = _np.load(OUT_DEFAULT / "ft_eval" / "behaviour_latents.npz")
st_ = _ls(); sp_ = _si(st_); er, sl = [], []
for k in ("train", "dev"):
    r, p, _ = _tn(st_, sp_[k]); er += list(r); sl += list(p)
key = {(st_["episode"][r], int(st_["person_id"][r, p])): i for i, (r, p) in enumerate(zip(er, sl))}
miw = _np.array([key.get((e, int(p)), -1) for e, p in zip(mw.episode, mw.person)]); okw = miw >= 0; yv2 = (Bl["yp"][okw] == 0)
from ours.labels import heuristic_set_labels as _hsl
_H = _hsl(); assert (_H["ok"] == okw).all(); yv3 = _H["y"]; yv2 = _H["y_near"]; bfw = _H["body_cos"]
CUEW = _cues.camera_feats_heuristic(mw, zw)[okw]; ldw = lambda tag, k: _np.vstack([_np.load(OUT / f"{tag}_s{k}" / "latents.npz")[s] for s in ("train", "dev")])[miw[okw]]
# ---- the same 12 camera features for the survey people ----
CUES = _cues.camera_feats_survey(z, ee, ss, hh, bb); VETO_S = _lab.veto(bf, pspd, cosv)
res = {}
for enc, tag in (("Hybrid", "hybrid_release_m"), ("STARS", "stars_release_m")):
    for cue in (True, False):
        for lab, yt in (("rule-v3 + veto", yv3), ("rule-v2", yv2)):
            name = f"{enc}{' + visual cues' if cue else ''} | trained on {lab}"; R_ = []
            for k in range(3):
                Xw = ldw(tag, k); Xs = np.load(OUT / f"{tag}_s{k}" / "human_latents_sns_native_all_filled.npy")
                if cue: Xw, Xs = np.hstack([Xw, CUEW]), np.hstack([Xs, CUES])
                m = _est.make_classifier().fit(Xw, yt); sc = m.predict_proba(Xs)[:, 1]
                p05 = (sc >= 0.5); pcv = run_fixed(sc)[1].astype(bool)
                R_.append({"AUROC": roc_auc_score(y, sc), "AP": average_precision_score(y, sc), "F1@0.5": f1(y, p05.astype(int)), "F1@0.5+veto": f1(y, (p05 & ~VETO_S).astype(int)),
                           "F1@cv": f1(y, pcv.astype(int)), "F1@cv+veto": f1(y, (pcv & ~VETO_S).astype(int)), "called@0.5": int(p05.sum())})
            res[name] = {k: [r[k] for r in R_] for k in R_[0]}
            print(f"{name:52s} AUROC {np.mean(res[name]['AUROC']):.3f} ({np.round(res[name]['AUROC'], 3).tolist()})  AP {np.mean(res[name]['AP']):.3f} | F1@0.5 {np.mean(res[name]['F1@0.5']):.3f} -> veto {np.mean(res[name]['F1@0.5+veto']):.3f} (called {np.mean(res[name]['called@0.5']):.0f}) | F1@cv {np.mean(res[name]['F1@cv']):.3f} -> veto {np.mean(res[name]['F1@cv+veto']):.3f}")
json.dump({"train_people": int(okw.sum()), "train_avoid_v3veto": int(yv3.sum()), "train_avoid_v2": int(yv2.sum()), "results": res}, open("reports/v3veto_transfer_survey.json", "w"), indent=1, default=float)
