"""Rule vs trained models, person -> robot (avoid vs rest), all 399 survey people: AUROC of the rule-v2 binary output, the rule's closest-approach score (no model) and the 3-seed transfer-probe ensembles of hybrid and STARS
(filled tracks), with paired clip-bootstrap differences. Usage: CUDA_VISIBLE_DEVICES=<gpu> python stage2/p2r/rule_vs_model_all399.py -> v1_stage2/stage2a/humanlabel/rule_vs_model.json"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(_SELF.parents[1]))
import all399_eval as E, hum_eval as H
from common import OUT
from p2r_data import R2_HORIZON
meta = E.meta; yp = E.yp; clips = E.clips
f = np.load(OUT / "sns_native_all" / "sns_test_filled.npz"); z = np.load(OUT / "sns_native_all" / "sns_test_v1.npz")
pos = f["pos"][meta.episode.values, meta.slot.values][..., :10, :2]; r = z["robot"][meta.episode.values][:, :10, :2]
rv = (r[:, -1] - r[:, 0]) / 9; pv = (pos[:, -1] - pos[:, 0]) / 9; rel0 = pos[:, 0] - r[:, 0]; relv = pv - rv
tc = np.clip(-(rel0 * relv).sum(-1) / ((relv * relv).sum(-1) + 1e-9), 0, R2_HORIZON); cpa = np.linalg.norm(rel0 + relv * tc[:, None], axis=-1); closing = -(rel0 * relv).sum(-1) / (np.linalg.norm(rel0, axis=-1) + 1e-9)
sc = {"rule binary": ((cpa < 1.75) & (closing > 0.1)).astype(float), "rule closest approach": -cpa}
for fam, (tag, var) in {"hybrid filled": ("hybrid_release_m", "sns_native_all_filled"), "STARS filled": ("stars_release_m", "sns_native_all_filled")}.items():
    ens = 0
    for s in (0, 1, 2): ens = ens + E.p3(f"{tag}_s{s}", np.load(OUT / f"{tag}_s{s}" / f"human_latents_{var}.npy"), "person") / 3
    sc[fam] = ens[:, 1]
uc = np.unique(clips); rng = np.random.default_rng(0); B = [np.concatenate([np.where(clips == c)[0] for c in rng.choice(uc, len(uc))]) for _ in range(500)]
cm = lambda a, b: int(((sc["rule binary"] == a) & (yp == b)).sum())
out = {"auroc": {k: float(H.auroc(yp, v)) for k, v in sc.items()}, "paired": {}, "rule_tp_fp_fn_tn": [cm(1, 1), cm(1, 0), cm(0, 1), cm(0, 0)]}
for m in ("hybrid filled", "STARS filled"):
    for ref in ("rule binary", "rule closest approach"):
        d = [H.auroc(yp[i], sc[m][i]) - H.auroc(yp[i], sc[ref][i]) for i in B]; out["paired"][f"{m} minus {ref}"] = [float(H.auroc(yp, sc[m]) - H.auroc(yp, sc[ref])), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
(OUT / "humanlabel" / "rule_vs_model.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out)[:400])
