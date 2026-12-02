"""Person -> robot 'avoid' on the 399 survey people: can anything beat the hand rule? Leave-recording-out CV (5 folds grouped by recording); every threshold (and the LR strength C) is chosen on the TRAINING recordings only (inner leave-one-recording-out).
Scorers: rule-v2 as is; P3 (probe trained on rule-v2 labels, scores from all399_eval machinery); LR on survey labels (hard or soft = annotator vote share) on the encoder latent; LR on geometry features (CPA, closing speed, ...); both together.
Output reports/p2r_improve.json + a printed table (F1 pooled over folds, clip-bootstrap 95% CI, AUROC, F1 on clear-agreement people). Usage: CUDA_VISIBLE_DEVICES=1 python stage2/p2r_improve.py  (venv scand-hst)"""
import os, sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent)); os.environ["SNS_DIR"] = "sns_native_all_filled"
import all399_eval as A
from p2r_data import rule_v2
from common import OUT
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

meta = pd.read_csv(OUT / "sns_native_all_filled/people.csv"); z = np.load(OUT / "sns_native_all_filled/sns_test_v1.npz"); y = (meta.person_action_label.values == 0).astype(int); pa0 = meta.pa0.values; rec = meta.recording.values; clips = meta["clip"].values
def f1(y, p):
    tp = ((p == 1) & (y == 1)).sum(); fp = ((p == 1) & (y == 0)).sum(); fn = ((p == 0) & (y == 1)).sum(); return 2 * tp / max(2 * tp + fp + fn, 1)
# ---- geometry features per person (survey frame, filled variant) ----
def geom(rb, ps):
    out = []
    for sl in (slice(0, 10), slice(0, 20)):
        r, p = rb[sl, :2], ps[sl, :2]; n = len(r) - 1; rv = (r[-1] - r[0]) / n; pv = (p[-1] - p[0]) / n; rel0 = p[0] - r[0]; relv = pv - rv
        tc = np.clip(-(rel0 @ relv) / (relv @ relv + 1e-9), 0, 20); cpa = np.linalg.norm(rel0 + relv * tc); closing = -(rel0 @ relv) / (np.linalg.norm(rel0) + 1e-9)
        out += [cpa, tc, closing, np.linalg.norm(pv), np.linalg.norm(rv), np.linalg.norm(rel0), np.linalg.norm(p[-1] - r[-1]), np.linalg.norm(p - r, axis=1).min()]
    rel = ps[-1, :2] - rb[-1, :2]; a = rb[-1, 2]; out += [np.cos(a) * rel[0] + np.sin(a) * rel[1], -np.sin(a) * rel[0] + np.cos(a) * rel[1]]
    return np.array(out, np.float64)
G = np.stack([geom(z["robot"][e], z["pos"][e, s]) for e, s in zip(meta.episode, meta.slot)]); G = np.nan_to_num(G); print("geometry features", G.shape)
rule = np.array([rule_v2(z["robot"][e][None, :10, :2], z["pos"][e, s][None, :10, :2])[0] for e, s in zip(meta.episode, meta.slot)]).astype(int)
# ---- encoder scores and latents ----
Pn = {}; LAT = {}
for tag, nm in (("hybrid_release_m", "hybrid"), ("stars_release_m", "STARS")):
    S = []; L = []
    for s in range(3):
        run = f"{tag}_s{s}"; hl = np.load(OUT / run / "human_latents_sns_native_all_filled.npy"); lat = np.load(OUT / run / "latents.npz"); L.append(hl)
        for h in range(3):
            lin, _ = A.fit_probe_k(lat["train"], A.Y["person"]["train"], lat["dev"], A.Y["person"]["dev"], h, 2); S.append(A.pred_k(lin, hl)[:, 1])
    Pn[nm] = np.mean(S, 0); LAT[nm] = L
ur = np.array(sorted(np.unique(rec))); FOLDS = [(np.where(~np.isin(rec, ur[i::5]))[0], np.where(np.isin(rec, ur[i::5]))[0]) for i in range(5)]
ths = None
def choose_thr(s, yy):
    cand = np.unique(np.quantile(s, np.linspace(0.3, 0.99, 120))); return max(cand, key=lambda t: f1(yy, (s >= t).astype(int)))
def run_fixed(score):   # scorer without survey-label fitting: only the threshold comes from training recordings
    pred = np.zeros(len(y), int); sc = score.astype(float)
    for tr, te in FOLDS: pred[te] = (sc[te] >= choose_thr(sc[tr], y[tr])).astype(int)
    return sc, pred
def run_lr(feats_list, soft=False, grid=(0.001, 0.01, 0.1, 1.0)):
    """feats_list: list of arrays [n,d] (one per encoder seed, predictions averaged) or a single-element list."""
    def fit_pred(tr, te, C):
        s = 0
        for X in feats_list:
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, class_weight="balanced"))
            if soft: m.fit(np.vstack([X[tr], X[tr]]), np.r_[np.ones(len(tr)), np.zeros(len(tr))], logisticregression__sample_weight=np.r_[pa0[tr], 1 - pa0[tr]] + 1e-6)
            else: m.fit(X[tr], y[tr])
            s = s + m.predict_proba(X[te])[:, 1] / len(feats_list)
        return s
    sc = np.zeros(len(y)); pred = np.zeros(len(y), int)
    for tr, te in FOLDS:
        trr = np.unique(rec[tr]); best = None
        for C in grid:   # inner leave-one-recording-out on the training recordings
            oof = np.zeros(len(tr))
            for r in trr: i = rec[tr] == r; oof[i] = fit_pred(tr[~i], tr[i], C)
            a = roc_auc_score(y[tr], oof)
            if best is None or a > best[0]: best = (a, C, oof)
        t = choose_thr(best[2], y[tr]); sc[te] = fit_pred(tr, te, best[1]); pred[te] = (sc[te] >= t).astype(int)
    return sc, pred
uc = np.unique(clips); rng = np.random.default_rng(0); BI = [np.concatenate([np.where(clips == c)[0] for c in rng.choice(uc, len(uc))]) for _ in range(500)]
clear = np.maximum(pa0, 1 - pa0) >= 0.6
def report(name, sc, pred):
    f = f1(y, pred); ci = np.percentile([f1(y[i], pred[i]) for i in BI], [2.5, 97.5]); tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    r = dict(F1=float(f), ci=[float(c) for c in ci], AUROC=float(roc_auc_score(y, sc)), tp=tp, fp=fp, fn=int(y.sum()) - tp, F1_clear=float(f1(y[clear], pred[clear])), n_clear=int(clear.sum()), pos_clear=int(y[clear].sum()), pred_pos=int(pred.sum())); print(f"{name:42s} F1 {f:.3f} [{ci[0]:.2f},{ci[1]:.2f}]  AUROC {r['AUROC']:.3f}  tp {tp} fp {fp} fn {r['fn']}  clear-only F1 {r['F1_clear']:.3f} (n {r['n_clear']}, avoid {r['pos_clear']})"); return r
res = {}
res["all-avoid"] = report("call everyone avoid", np.ones(len(y)), np.ones(len(y), int))
res["rule-v2 (no learning)"] = report("rule-v2 (no learning)", rule.astype(float), rule)
for nm in ("hybrid", "STARS"):
    res[f"P3 {nm} (rule-label probe)"] = report(f"P3 {nm} (rule labels, thr on train)", *run_fixed(Pn[nm]))
res["geometry LR"] = report("geometry features, survey labels", *run_lr([G]))
for nm in ("hybrid", "STARS"):
    res[f"latent LR {nm} hard"] = report(f"latent LR {nm}, survey labels hard", *run_lr(LAT[nm]))
    res[f"latent LR {nm} soft"] = report(f"latent LR {nm}, survey labels soft", *run_lr(LAT[nm], soft=True))
    res[f"latent+geometry LR {nm}"] = report(f"latent + geometry LR {nm}", *run_lr([np.hstack([L, G]) for L in LAT[nm]]))
    res[f"P3 score + geometry LR {nm}"] = report(f"P3 score + geometry LR {nm}", *run_lr([np.hstack([Pn[nm][:, None], G])]))
Path(OUT.parents[1] / "../../scand-hst/reports").mkdir(exist_ok=True, parents=True); (Path(__file__).resolve().parents[1] / "reports/p2r_improve.json").write_text(json.dumps(res, indent=1)); print("done")
