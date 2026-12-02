"""STARS vs STARS + HST forecast with the same classifier protocol as classifier_compare_mt.py (A: train->dev, B: grouped CV). Output reports/classifier_compare_fc.{md,json}"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
"""Linear-classifier comparison on the FULL STARS train+dev nodes (12,351): frozen latents of retrained STARS, hybrid and Multi-Transmotion (fine-tuned trajectory-only; latents from latent_full_mt.py) -> standardised multinomial/binary logistic regression (C=0.3, no class weights).
Protocol A (main): probe fit on the train nodes, scored on the dev nodes (STARS' own held-out split). Protocol B: recording-grouped 5-fold CV over all nodes (pooled).
robot-person (STARS heuristic labels): 5-class argmax; macro-F1 over avoid / follow / not consider (STARS' metric 'macro_F1_3'; overtake and yield are predicted but too rare to score) and per-class F1.
person-robot (rule-v2 avoid vs rest; circular, computed from robot + person positions): F1 of avoid at threshold 0.5 and at a threshold tuned on the TRAIN side only (max F1 on out-of-fold train predictions, recording-grouped 5-fold); AUROC for reference.
CIs = bootstrap over recordings of the scored nodes. Usage: SNS_DIR=sns_native_all_filled PYTHONPATH=src:stage2 python stage2/classifier_compare_mt.py (venv scand-hst). Output reports/classifier_compare_mt.{md,json}"""
import os, sys, json, warnings
from pathlib import Path
os.environ.setdefault("SNS_DIR", "sns_native_all_filled"); warnings.filterwarnings("ignore")
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(_SELF.parents[1]))
from common import OUT, load_store, split_indices, target_nodes
import all399_eval as A
st = load_store(); sp = split_indices(st); er = []; ntr = 0
for k in ("train", "dev"):
    r, p, _ = target_nodes(st, sp[k]); er += list(r)
    if k == "train": ntr = len(r)
er = np.array(er); rec = st["recording"][er]; n = len(er)
yr = np.concatenate([A.Y["robot"]["train"], A.Y["robot"]["dev"]]).astype(int); ya = (np.concatenate([A.Y["person"]["train"], A.Y["person"]["dev"]]) == 1).astype(int)
FC = OUT.parent.parent / "v1_stage2_fc/stage2a"; ld = lambda d, r: np.vstack([np.load(d / r / "latents.npz")[q] for q in ("train", "dev")])
X = {"STARS": ld(OUT, "stars_release_m_s0"), "STARS + HST forecast": ld(FC, "stars_fc_s0"), "Hybrid": ld(OUT, "hybrid_release_m_s0"), "Hybrid + HST forecast": ld(FC, "hybrid_fc_s0")}
assert all(len(v) == n for v in X.values()); tr, dv = np.arange(ntr), np.arange(ntr, n); print("nodes", n, "train", ntr, "dev", n - ntr, "dev recordings", len(np.unique(rec[dv])), "| dev avoid(rule-v2)", int(ya[dv].sum()), "r2p dev counts", np.bincount(yr[dv], minlength=5))
mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.3))
def f1b(y, p): tp = ((p == 1) & (y == 1)).sum(); return 2 * tp / max(2 * tp + ((p == 1) & (y == 0)).sum() + ((p == 0) & (y == 1)).sum(), 1)
def tune(x, y, g):
    o = np.zeros(len(y))
    for a, b in GroupKFold(5).split(x, y, g): o[b] = mk().fit(x[a], y[a]).predict_proba(x[b])[:, 1]
    c = np.unique(np.quantile(o, np.linspace(0.3, 0.995, 120))); return max(c, key=lambda t: f1b(y, (o >= t).astype(int)))
def run(x, trn, tst):
    m5 = mk().fit(x[trn], yr[trn]); pr = np.full(len(tst), 4); pr = m5.predict(x[tst]); pa = mk().fit(x[trn], ya[trn]).predict_proba(x[tst])[:, 1]; t = tune(x[trn], ya[trn], rec[trn]); return pr, pa, t
def metrics(idx, pr, pa, t, boots):
    y5, ya_ = yr[idx], ya[idx]; g = rec[idx]
    def m(sel):
        a, b, c, d = y5[sel], pr[sel], ya_[sel], pa[sel]; f = f1_score(a, b, labels=[0, 1, 4], average=None, zero_division=0)
        return [f.mean(), f[0], f[1], f[2], f1b(c, (d >= .5).astype(int)), f1b(c, (d >= t).astype(int)), roc_auc_score(c, d) if c.min() != c.max() else np.nan]
    base = m(np.arange(len(idx))); ur = np.unique(g); gi = [np.where(g == r)[0] for r in ur]; rng = np.random.default_rng(0)
    B = np.array([m(np.concatenate([gi[i] for i in rng.integers(0, len(ur), len(ur))])) for _ in range(boots)]); ci = np.nanpercentile(B, [2.5, 97.5], axis=0)
    return base, ci
NAMES = ["r2p macro-F1 (3 cls)", "F1 avoid", "F1 follow", "F1 not consider", "p2r F1 avoid @0.5", "p2r F1 avoid @tuned", "p2r AUROC"]; res = {}
for nm, x in X.items():
    pr, pa, t = run(x, tr, dv); res[(nm, "A")] = (*metrics(dv, pr, pa, t, 300), t)
    prB = np.zeros(n, int); paB = np.zeros(n); ts = []
    for a, b in GroupKFold(5).split(x, yr, rec): p_, q_, t_ = run(x, a, b); prB[b] = p_; paB[b] = q_; ts.append(t_)
    res[(nm, "B")] = (*metrics(np.arange(n), prB, paB, float(np.mean(ts)), 300), float(np.mean(ts)))   # pooled; tuned F1 uses the mean of the five fold thresholds
    print(nm, "A", np.round(res[(nm, "A")][0], 3), "thr", round(res[(nm, "A")][2], 3), flush=True)
base_a = ya[dv].mean(); lines = []
for prot, ttl in (("A", "A. probe trained on train nodes, scored on dev nodes"), ("B", "B. recording-grouped 5-fold CV over all 12,351 nodes")):
    lines += [f"**{ttl}**", "", "| input | " + " | ".join(NAMES) + " | tuned thr |", "|---|" + "---|" * (len(NAMES) + 1)]
    for nm in X:
        b, ci, t = res[(nm, prot)]; lines.append(f"| {nm} | " + " | ".join(f"{b[i]:.2f} [{ci[0, i]:.2f}, {ci[1, i]:.2f}]" for i in range(len(NAMES))) + f" | {t:.2f} |")
    lines.append("")
open(_SELF.parents[2] / "reports/classifier_compare_fc.md", "w").write("\n".join(lines)); json.dump({f"{k[0]}|{k[1]}": {"metrics": dict(zip(NAMES, map(float, v[0]))), "tuned_threshold": float(v[2])} for k, v in res.items()}, open(_SELF.parents[2] / "reports/classifier_compare_fc.json", "w"), indent=1)
print("\n".join(lines)); print("dev avoid base rate", round(float(base_a), 3), "| all-avoid F1", round(2 * base_a / (1 + base_a), 3))
