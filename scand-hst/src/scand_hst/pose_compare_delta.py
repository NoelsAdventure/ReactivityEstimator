"""Effect of the box source on the skeleton models: SNS boxes (v1_poses/<m>.npz) versus ViTDet-H boxes (v1_poses/<m>_vitdet.npz), same frames, same models. Per model: coverage, joint displacement between the two runs (box-height units), body/head yaw change (deg), orientation-proxy summary side by side.
Usage: python -m scand_hst.pose_compare_delta   (after pose_compare / pose_compare2 with and without POSE_BOXES=vitdet)"""
import json
import numpy as np
from .pose_common import OUTD, MAP, REPORTS, load_refs
from .pose_compare import MODELS, wrap, yaws, J, TORSO, THR, THR_VIT
import os

import csv
rows = list(csv.DictReader(open(REPORTS / "sns_det/refs_vitdet.csv"))); keep = np.array([r["box_src"] == "vitdet" for r in rows]); H = np.array([float(r["y1"]) - float(r["y0"]) for r in rows]); res = {"rows_compared": int(keep.sum())}


def get(m, suf):
    z = np.load(OUTD / f"{m}{suf}.npz", allow_pickle=True); lay = str(z["layout"]); idx = MAP[lay]; thr = THR_VIT if m.startswith("vitpose") else THR[lay]; sc = np.nan_to_num(z["score"][:, idx], nan=0.0)
    return dict(kp=z["kp2d"][:, idx], k3=z["kp3d"][:, idx], valid=(sc >= thr) & np.isfinite(z["kp2d"][:, idx, 0]), lay=lay)


for m in MODELS:
    a, b = get(m, ""), get(m, "_vitdet"); both = a["valid"] & b["valid"] & keep[:, None]; d = np.linalg.norm(a["kp"] - b["kp"], axis=-1) / H[:, None]; d = np.where(both, d, np.nan); out = dict(
        torso_valid_sns=float((a["valid"][:, TORSO].all(1) & keep).sum() / keep.sum()), torso_valid_vitdet=float((b["valid"][:, TORSO].all(1) & keep).sum() / keep.sum()),
        joint_shift_median=float(np.nanmedian(d)), joint_shift_p90=float(np.nanpercentile(d, 90)), joint_shift_p99=float(np.nanpercentile(d, 99)))
    if a["lay"] in ("blaze33", "wholebody133", "op25_smpl44"):
        ya, yb = yaws(a["k3"], a["valid"]), yaws(b["k3"], b["valid"])
        for nm, i in (("body", 0), ("head", 1)): e = np.abs(wrap(ya[i] - yb[i])); e = np.degrees(e[np.isfinite(e) & keep]); out[f"{nm}_yaw_change_deg"] = dict(median=float(np.median(e)), p90=float(np.percentile(e, 90)), over30=float((e > 30).mean()), n=int(len(e)))
    res[m] = out
def load(p): return json.load(open(p))
for tag, d in (("sns", REPORTS / "pose_compare"), ("vitdet", REPORTS / "pose_compare_vitdet")):
    o = load(d / "orientation_baselines.json"); res[f"orientation_proxy_{tag}"] = {k: dict(all=v["all"], crossing=v["crossing"][0], crossing_flipped=v["crossing"][1]) for k, v in o["models"].items()}
(REPORTS / "pose_compare_vitdet" / "delta_vs_sns_boxes.json").write_text(json.dumps(res, indent=1))
L = [f"rows compared: {res['rows_compared']} (10 fallback rows excluded)", "", "| model | torso valid SNS box / ViTDet box | joint shift median / p90 / p99 (box heights) | body yaw change median / p90 / >30 deg | head yaw change median / p90 / >30 deg |", "|---|---|---|---|---|"]
for m in MODELS:
    r = res[m]; by = r.get("body_yaw_change_deg"); hy = r.get("head_yaw_change_deg"); L.append(f"| {m} | {r['torso_valid_sns']:.1%} / {r['torso_valid_vitdet']:.1%} | {r['joint_shift_median']:.4f} / {r['joint_shift_p90']:.4f} / {r['joint_shift_p99']:.4f} | " + (f"{by['median']:.1f} / {by['p90']:.1f} / {by['over30']:.1%} | {hy['median']:.1f} / {hy['p90']:.1f} / {hy['over30']:.1%} |" if by else "- | - |"))
L += ["", "orientation proxy (median deg to walking direction; crossing split (flipped share)): SNS box vs ViTDet-H box", "| signal | all SNS / ViTDet | crossing SNS / ViTDet |", "|---|---|---|"]
for k in res["orientation_proxy_sns"]:
    a, b = res["orientation_proxy_sns"][k], res["orientation_proxy_vitdet"][k]; L.append(f"| {k} | {a['all']:.0f} / {b['all']:.0f} | {a['crossing']:.0f} ({a['crossing_flipped']:.0%}) / {b['crossing']:.0f} ({b['crossing_flipped']:.0%}) |")
(REPORTS / "pose_compare_vitdet" / "delta_vs_sns_boxes.md").write_text("\n".join(L)); print("\n".join(L))
