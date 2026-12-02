"""Does each person carry the same robot->person label in STARS's eval file (stars/data/social_nav_eval_combined.h5, 60 samples, 372 human nodes) and in my survey table (399 people, votes from common_answers.json q_robot_action_p*)?
There is no id link between the two, so people are matched by their 5-class vote vector (action_probs): per h5 sample, the best of the 60 clips by Hungarian assignment on L1 distance. Reports per-sample match, people with an exact vote match, and label agreement. Usage: python stage2/p2r/label_compare.py (venv scand-hst)"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, h5py
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, str(_SELF.parents[1])); from common import OUT, WS
CLS = {"avoiding": 0, "following": 1, "overtaking": 2, "yielding to": 3, "not considering": 4}
SNS = WS / "datasets/socialnav_sub/data"; meta = pd.read_csv(OUT / "sns_native_all_filled/people.csv")
P = np.stack([np.zeros(5)] * len(meta)); 
for i, (c, p) in enumerate(zip(meta["clip"], meta.person)):
    ca = json.loads((SNS / f"human_labels/{c}/common_answers.json").read_text()); v = np.zeros(5)
    for s_, q in zip(ca[f"q_robot_action_p{p}"], ca[f"q_robot_action_p{p}_probabilities"]): v[CLS[s_]] = q
    P[i] = v
clips = sorted(meta["clip"].unique()); byclip = {c: np.where(meta["clip"].values == c)[0] for c in clips}
f = h5py.File(WS / "stars/data/social_nav_eval_combined.h5", "r"); names = sorted(f.keys(), key=lambda s: int(s.split("_")[1])); rows = []; det = []
for n in names:
    g = f[n]; nt = g["node_type"][:]; H = g["action_probs"][:][nt == 1]; hl = g["action_label"][:][nt == 1]; best = None
    for c in clips:
        Q = P[byclip[c]]; D = np.abs(H[:, None] - Q[None]).sum(2); r, cc = linear_sum_assignment(D); score = D[r, cc].sum() + 10 * (abs(len(H) - len(Q)))
        if best is None or score < best[0]: best = (score, c, r, cc, D)
    sc, c, r, cc, D = best; ex = D[r, cc] < 1e-3; idx = byclip[c][cc]
    for a, b, e in zip(r, idx, ex): det.append(dict(sample=n, clip=c, person=int(meta.person[b]), h5_label=int(hl[a]), my_label=int(meta.label[b]), exact_votes=bool(e), l1=float(D[a, cc[list(r).index(a)]])))
    rows.append(dict(sample=n, n_h5=len(H), best_clip=c, n_clip=len(byclip[c]), exact=int(ex.sum()), mean_l1=float(D[r, cc].mean()), unmatched_h5=len(H) - len(r), clip_extra=len(byclip[c]) - len(r)))
S = pd.DataFrame(rows); d = pd.DataFrame(det)
print("samples", len(S), "| distinct best clips", S.best_clip.nunique(), "| h5 people", S.n_h5.sum(), "| people with an exact vote match in the best clip", int(S.exact.sum()), "(%.0f%%)" % (100 * S.exact.sum() / S.n_h5.sum()))
print("samples where ALL h5 people match exactly:", int((S.exact == S.n_h5).sum()), "| samples where none do:", int((S.exact == 0).sum()))
print("best clip has same people count as h5 sample:", int((S.n_h5 == S.n_clip).sum()), "of", len(S), "| extra people in clip not in h5 (sum):", int((S.n_clip - S.n_h5).clip(lower=0).sum()))
print("\nper-person label agreement among matched people (all assigned):", round((d.h5_label == d.my_label).mean(), 3), "| exact-vote people:", round((d[d.exact_votes].h5_label == d[d.exact_votes].my_label).mean(), 3), "n", int(d.exact_votes.sum()))
print("non-exact people:", int((~d.exact_votes).sum()), "agree", round((d[~d.exact_votes].h5_label == d[~d.exact_votes].my_label).mean(), 3))
print("\nconfusion h5 label (rows) vs my label (cols), all assigned:\n", pd.crosstab(d.h5_label, d.my_label))
print("\nworst samples:\n", S.sort_values("mean_l1", ascending=False).head(10).to_string(index=False))
S.to_csv(_SELF.parents[2] / "reports/label_compare_samples.csv", index=False); d.to_csv(_SELF.parents[2] / "reports/label_compare_people.csv", index=False)
