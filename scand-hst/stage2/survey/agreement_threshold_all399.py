"""Stricter test positives: score person -> robot (avoid vs rest) only on survey people whose annotators agree on the label at least THR (top vote share of q_person_action; 5 classes), all 399 people as the starting point.
For each threshold: how many people and how many avoid people are kept, and AUROC (clip bootstrap) of the 3-seed ensembles of hybrid (filled, masked) and STARS (filled), for the transfer probe (P3) and survey-label CV (P2a),
plus the rule's own closest-approach score (no model). If AUROC rises a lot with agreement, label noise is what limits the score. A person kept at a threshold keeps the argmax label (ties go to the lower class, as everywhere else).
Usage: CUDA_VISIBLE_DEVICES=<gpu> python stage2/survey/agreement_threshold_all399.py -> v1_stage2/stage2a/humanlabel/agreement_threshold.json"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(_SELF.parents[1]))
import all399_eval as E
import hum_eval as H
from common import OUT
from p2r_data import R2_HORIZON

meta = E.meta; yp = E.yp; clips = E.clips; PA = meta[[f"pa{i}" for i in range(5)]].values; top = PA.max(1); THR = [0.0, 0.5, 0.6, 0.7, 0.8]
FAMS = {"hybrid, filled": ("hybrid_release_m", "sns_native_all_filled"), "hybrid, masked": ("hybrid_release_m", "sns_native_all"), "STARS, filled": ("stars_release_m", "sns_native_all_filled"), "STARS, masked": ("stars_release_ma", "sns_native_all")}   # STARS masked = retrained with random masking, scored on the masked windows
P = {}
for fam, (tag, variant) in FAMS.items():
    for prot in ("P3", "P2a"):
        ens = 0
        for s in (0, 1, 2):
            hl = np.load(OUT / f"{tag}_s{s}" / f"human_latents_{variant}.npy"); ens = ens + (E.p3(f"{tag}_s{s}", hl, "person") if prot == "P3" else E.cv(hl, yp, 2)) / 3
        P[(fam, prot)] = ens[:, 1]
    print("predictions done:", fam, flush=True)
f = np.load(OUT / "sns_native_all" / "sns_test_filled.npz"); pos = f["pos"][meta.episode.values, meta.slot.values][..., :10, :2]
z = np.load(OUT / "sns_native_all" / "sns_test_v1.npz"); r = z["robot"][meta.episode.values][:, :10, :2]; n = 9
rv = (r[:, -1] - r[:, 0]) / n; pv = (pos[:, -1] - pos[:, 0]) / n; rel0 = pos[:, 0] - r[:, 0]; relv = pv - rv
tc = np.clip(-(rel0 * relv).sum(-1) / ((relv * relv).sum(-1) + 1e-9), 0, R2_HORIZON); cpa = np.linalg.norm(rel0 + relv * tc[:, None], axis=-1); P[("rule closest approach", "no model")] = -cpa
uc = np.unique(clips); rng = np.random.default_rng(0); BIDX = [np.concatenate([np.where(clips == c)[0] for c in rng.choice(uc, len(uc))]) for _ in range(300)]
out = {"thresholds": {}}
for thr in THR:
    keep = top >= thr; ks = np.where(keep)[0]; kk = np.zeros(len(yp), bool); kk[ks] = True
    row = {"people": int(keep.sum()), "avoid": int(yp[keep].sum()), "rest": int((1 - yp[keep]).sum()), "lost_people": int((~keep).sum()), "lost_avoid": int(yp[~keep].sum()),
           "median_avoid_share_of_avoid": float(np.median(meta.pa0.values[keep & (yp == 1)])) if (keep & (yp == 1)).any() else None, "models": {}}
    for (fam, prot), sc in P.items():
        a = H.auroc(yp[ks], sc[ks]); d = []
        for ix in BIDX:
            ix = ix[kk[ix]]
            if len(np.unique(yp[ix])) == 2: d.append(H.auroc(yp[ix], sc[ix]))
        row["models"][f"{fam} | {prot}"] = {"AUROC": float(a), "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    out["thresholds"][str(thr)] = row; print(f"threshold {thr:.1f}: keep {row['people']} (avoid {row['avoid']}), lost {row['lost_people']}", {k: round(v["AUROC"], 3) for k, v in row["models"].items()}, flush=True)
bins = {"top share 0.5 or less": int((top <= 0.5).sum()), "0.5 to 0.6 (exclusive)": int(((top > 0.5) & (top < 0.6)).sum()), "0.6 to 0.7": int(((top >= 0.6) & (top < 0.7)).sum()), "0.7 to 0.8": int(((top >= 0.7) & (top < 0.8)).sum()), "0.8 to 1.0": int((top >= 0.8).sum())}
out["top_share_bins"] = bins; out["n"] = int(len(yp)); (OUT / "humanlabel" / "agreement_threshold.json").write_text(json.dumps(out, indent=1)); print(bins)
