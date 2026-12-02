"""F1 on the validation split (the split the probe epoch is selected on, so optimistic). Robot->person: 5-class argmax probe, per-class F1 (avoid, follow, not_consider) and macro-3, for retrained hybrid + STARS encoders (3 seeds x 3 heads, stage-2 'dev' split) and the released STARS encoder (its own val split, 3 probe seeds).
Person->robot: 2-class probe on rule-v2 labels, avoid F1 at argmax, on the dev split. Usage: CUDA_VISIBLE_DEVICES=1 python stage2/p2r/val_f1.py (venv scand-hst)"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import os, sys, json
os.environ["SNS_DIR"] = "sns_native_all_filled"; sys.path.insert(0, os.path.dirname(os.path.dirname(str(_SELF))))
import numpy as np, torch
from sklearn.metrics import f1_score
import all399_eval as A
from common import OUT
def pc(y, p, k): f = f1_score(y, p, labels=np.arange(k), average=None, zero_division=0); return f
res = {}
TAGS = os.environ.get("TAGS", "hybrid_release_m,stars_release_m").split(","); OUTJ = os.environ.get("OUTJ", "val_f1.json")
for tag in TAGS:
    R, P = [], []
    for s in range(3):
        lat = np.load(OUT / f"{tag}_s{s}" / "latents.npz")
        for h in range(3):
            lin, _ = A.fit_probe_k(lat["train"], A.Y["robot"]["train"], lat["dev"], A.Y["robot"]["dev"], h, 5); f = pc(A.Y["robot"]["dev"], A.pred_k(lin, lat["dev"]).argmax(1), 5); R.append([f[0], f[1], f[4], f[[0, 1, 4]].mean()])
            lin, _ = A.fit_probe_k(lat["train"], A.Y["person"]["train"], lat["dev"], A.Y["person"]["dev"], h, 2); f = pc(A.Y["person"]["dev"], A.pred_k(lin, lat["dev"]).argmax(1), 2); P.append(f[1])
    R = np.mean(R, 0); res[tag] = dict(r2p_avoid=R[0], r2p_follow=R[1], r2p_not_consider=R[2], r2p_macro3=R[3], p2r_avoid_f1_rule_labels=float(np.mean(P)), n_dev_nodes=len(A.Y["robot"]["dev"]), dev_class_counts=np.bincount(A.Y["robot"]["dev"], minlength=5).tolist(), dev_rule_pos=float(A.Y["person"]["dev"].mean()))
print(json.dumps(res, indent=1, default=float))
json.dump(res, open(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(str(_SELF)))), "reports/" + OUTJ), "w"), indent=1, default=float)
