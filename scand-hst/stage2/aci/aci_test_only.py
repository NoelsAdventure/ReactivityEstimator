"""Weighting at TEST time only. Encoder = aci_none_obs_s<seed> (leak-closed, trained without any penalty). The classifier (LR C=0.3 balanced,
5-fold recording-grouped CV; figure protocol: 3,672 people, rule-v2 person->robot) is trained on UNWEIGHTED latents of the training folds; the
held-out fold is scored with latents extracted under the per-person ACI attention weighting b_k = -log(1 + q_k/(f*q0_k)), or with the forecast cut out.
Output reports/aci_test_only.json. Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; python stage2/aci/aci_test_only.py"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import sys, json
import numpy as np, torch
sys.path.insert(0, "stage2")
import aci_penalty_sweep as P
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
MODES = [("no weighting", ("const", 0.0)), ("ACI per-person, q0_k x1", ("aci", 1.0)), ("ACI per-person, q0_k x0.25", ("aci", 0.25)),
         ("ACI per-person, q0_k x0.05", ("aci", 0.05)), ("forecast cut out", ("const", -1e9))]
y, g, ok, mi = P.y, P.g, P.ok, P.mi; res = {}
for seed in (0, 1, 2):
    m = P.AA.make_gated(P.S.build_model(P.dev), obs_only=True); m.load_state_dict(torch.load(P.C.OUT / f"aci_none_obs_s{seed}/best.pt", map_location=P.dev)); m.eval()
    L = {n: np.vstack([P.latents(m, P.sp[s], md) for s in ("train", "dev")])[mi[ok]] for n, md in MODES}
    for n in L:
        pred = np.zeros(len(y), int)
        for tr, te in GroupKFold(5).split(L["no weighting"], y, g):
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", C=0.3)).fit(L["no weighting"][tr], y[tr])
            pred[te] = clf.predict(L[n][te])
        f = float(f1_score(y, pred)); res.setdefault(n, {})[seed] = {"F1": f, "called_avoid": int(pred.sum())}
        print(f"seed {seed} test-time {n:28s} F1 {f:.3f}  called avoid {int(pred.sum())}", flush=True)
json.dump(res, open("reports/aci_test_only.json", "w"), indent=1)
for n, v in res.items(): print(f"{n:30s} mean F1 {np.mean([x['F1'] for x in v.values()]):.3f} per seed {[round(x['F1'], 3) for x in v.values()]}  called avoid {[x['called_avoid'] for x in v.values()]}")
