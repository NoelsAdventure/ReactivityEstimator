"""Score person->robot avoid only on people the annotators agree on (binary agreement max(pa0, 1-pa0) >= a), train on all or on clear people only, and make the score spread over 0..1 (calibrated to the annotator vote share, plus a rank score).
Leave-recording-out CV (5 folds); LR strength, threshold and the subset-specific threshold all come from training recordings only. Selecting the clear-agreement people uses the labels, so this is a diagnostic, not a deployable metric.
Output reports/p2r_clear.json + table. Usage: CUDA_VISIBLE_DEVICES=1 python stage2/p2r_clear.py (venv scand-hst)"""
import os, sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent)); os.environ["SNS_DIR"] = "sns_native_all_filled"
import all399_eval as A
from common import OUT
from p2r_data import rule_v2
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
CACHE = Path(__file__).resolve().parents[1] / "reports/p2r_clear_cache.npz"
meta = pd.read_csv(OUT / "sns_native_all_filled/people.csv"); z = np.load(OUT / "sns_native_all_filled/sns_test_v1.npz"); y = (meta.person_action_label.values == 0).astype(int); pa0 = meta.pa0.values; rec = meta.recording.values; clips = meta["clip"].values; agree = np.maximum(pa0, 1 - pa0)
def f1(y, p): tp = ((p == 1) & (y == 1)).sum(); return 2 * tp / max(2 * tp + ((p == 1) & (y == 0)).sum() + ((p == 0) & (y == 1)).sum(), 1)
def geom(rb, ps):
    out = []
    for sl in (slice(0, 10), slice(0, 20)):
        r, p = rb[sl, :2], ps[sl, :2]; n = len(r) - 1; rv = (r[-1] - r[0]) / n; pv = (p[-1] - p[0]) / n; rel0 = p[0] - r[0]; relv = pv - rv
        tc = np.clip(-(rel0 @ relv) / (relv @ relv + 1e-9), 0, 20); cpa = np.linalg.norm(rel0 + relv * tc); closing = -(rel0 @ relv) / (np.linalg.norm(rel0) + 1e-9)
        out += [cpa, tc, closing, np.linalg.norm(pv), np.linalg.norm(rv), np.linalg.norm(rel0), np.linalg.norm(p[-1] - r[-1]), np.linalg.norm(p - r, axis=1).min()]
    rel = ps[-1, :2] - rb[-1, :2]; a = rb[-1, 2]; out += [np.cos(a) * rel[0] + np.sin(a) * rel[1], -np.sin(a) * rel[0] + np.cos(a) * rel[1]]; return np.array(out)
if CACHE.exists(): c = np.load(CACHE); G, P3h, P3s = c["G"], c["P3h"], c["P3s"]
else:
    G = np.nan_to_num(np.stack([geom(z["robot"][e], z["pos"][e, s]) for e, s in zip(meta.episode, meta.slot)])); P = {}
    for tag in ("hybrid_release_m", "stars_release_m"):
        S = []
        for s in range(3):
            run = f"{tag}_s{s}"; hl = np.load(OUT / run / "human_latents_sns_native_all_filled.npy"); lat = np.load(OUT / run / "latents.npz")
            for h in range(3): lin, _ = A.fit_probe_k(lat["train"], A.Y["person"]["train"], lat["dev"], A.Y["person"]["dev"], h, 2); S.append(A.pred_k(lin, hl)[:, 1])
        P[tag] = np.mean(S, 0)
    P3h, P3s = P["hybrid_release_m"], P["stars_release_m"]; np.savez(CACHE, G=G, P3h=P3h, P3s=P3s)
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
FEATS = {"P3 hybrid+STARS (logit)": np.c_[lg(P3h), lg(P3s)], "geometry + P3 (hybrid, STARS)": np.c_[G, lg(P3h), lg(P3s)]}
ur = np.array(sorted(np.unique(rec))); FOLDS = [(np.where(~np.isin(rec, ur[i::5]))[0], np.where(np.isin(rec, ur[i::5]))[0]) for i in range(5)]
SUBS = {"all people": np.ones(len(y), bool), "agreement >= 0.6": agree >= 0.6, "agreement >= 0.7": agree >= 0.7, "agreement >= 0.8": agree >= 0.8}
def thr(s, yy, m):
    cand = np.unique(np.quantile(s[m], np.linspace(0.3, 0.995, 150))); return max(cand, key=lambda t: f1(yy[m], (s[m] >= t).astype(int)))
def fit_predict(kind, X, tr, te, C, trainmask):
    t2 = tr[trainmask[tr]]
    if kind == "gbm": m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, l2_regularization=1.0, class_weight="balanced"); m.fit(X[t2], y[t2]); return m.predict_proba(X[te])[:, 1]
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
    if kind == "soft": m.fit(np.vstack([X[t2], X[t2]]), np.r_[np.ones(len(t2)), np.zeros(len(t2))], logisticregression__sample_weight=np.r_[pa0[t2], 1 - pa0[t2]] + 1e-6)
    else: m.fit(X[t2], y[t2])
    return m.predict_proba(X[te])[:, 1]
def run(kind, X, trainmask, grid=(0.01, 0.1, 1.0)):
    sc = np.zeros(len(y)); T = {k: np.zeros(len(y)) for k in SUBS}
    for tr, te in FOLDS:
        trr = np.unique(rec[tr]); best = None
        for C in (grid if kind != "gbm" else (0,)):
            oof = np.zeros(len(tr))
            for r in trr: i = rec[tr] == r; oof[i] = fit_predict(kind, X, tr[~i], tr[i], C, trainmask)
            a = roc_auc_score(y[tr][trainmask[tr]], oof[trainmask[tr]]) if trainmask[tr].sum() else 0
            if best is None or a > best[0]: best = (a, C, oof)
        sc[te] = fit_predict(kind, X, tr, te, best[1], trainmask)
        for k, mk in SUBS.items(): T[k][te] = thr(best[2], y[tr], mk[tr] if False else mk[tr]) if False else 0
        for k, mk in SUBS.items(): ms = np.zeros(len(y), bool); ms[tr] = mk[tr]; o = np.zeros(len(y)); o[tr] = best[2]; T[k][te] = thr(o, y, ms)
    return sc, T
uc = np.unique(clips); rng = np.random.default_rng(0); BI = [np.concatenate([np.where(clips == c)[0] for c in rng.choice(uc, len(uc))]) for _ in range(300)]
out = {}; print(f"{'model | trained on':52s} " + " | ".join(f"{k:>24s}" for k in SUBS))
def show(name, sc, T):
    cells = []; r = {}
    for k, mk in SUBS.items():
        pred = (sc >= T[k]).astype(int); idx = np.where(mk)[0]; f = f1(y[idx], pred[idx]); ci = np.percentile([f1(y[np.intersect1d(i, idx)], pred[np.intersect1d(i, idx)]) for i in BI[:150]], [2.5, 97.5]); au = roc_auc_score(y[idx], sc[idx]); r[k] = dict(F1=float(f), ci=[float(c) for c in ci], AUROC=float(au), n=int(len(idx)), avoid=int(y[idx].sum())); cells.append(f"F1 {f:.2f} [{ci[0]:.2f},{ci[1]:.2f}] AUC {au:.2f}")
    print(f"{name:52s} " + " | ".join(f"{c:>24s}" for c in cells)); out[name] = r
rule = np.array([rule_v2(z["robot"][e][None, :10, :2], z["pos"][e, s][None, :10, :2])[0] for e, s in zip(meta.episode, meta.slot)]).astype(float)
Tr = {k: np.full(len(y), 0.5) for k in SUBS}; show("rule-v2 (no learning)", rule, Tr)
allm = np.ones(len(y), bool); clr = agree >= 0.6
for fname, X in FEATS.items():
    for kind in ("hard", "soft", "gbm"):
        for tm_name, tm in (("all", allm), ("clear>=0.6", clr)):
            sc, T = run(kind, X, tm); nm = f"{kind} on {fname} | train {tm_name}"; show(nm, sc, T); out[nm]["_scores"] = {"avoid_pctl_50_90": [float(np.percentile(sc[y == 1], 50)), float(np.percentile(sc[y == 1], 90))], "non_pctl_50_90": [float(np.percentile(sc[y == 0], 50)), float(np.percentile(sc[y == 0], 90))], "avoid_ge_0.5": int((sc[y == 1] >= 0.5).sum()), "avoid_ge_0.7": int((sc[y == 1] >= 0.7).sum()), "max": float(sc.max())}
(Path(__file__).resolve().parents[1] / "reports/p2r_clear.json").write_text(json.dumps(out, indent=1)); print("done")
