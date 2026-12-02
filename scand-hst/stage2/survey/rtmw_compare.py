"""BlazePose vs RTMW3D-x on the SAME 2,683 SNS person-frames (same boxes). No ground-truth keypoints exist, so this compares coverage, agreement on shared joints and temporal stability only.
Checks fixed before looking: (1) torso coverage (both shoulders + both hips valid; BlazePose vis>=0.5, RTMW3D score>=0.5, with 0.3/0.7 as sensitivity), (2) 2D agreement on 17 shared joints in box-height units,
(3) jitter = mean |second difference| over 3 consecutive frames of torso joints relative to the box centre, in box-height units, on frames where both are valid. Output reports/rtmw3d_compare.json."""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import hashlib, json
from pathlib import Path
import numpy as np
WS = _SELF.parents[3]; B = WS / "datasets/scand_stars_aligned"
BP = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]; CO = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
NAMES = "nose Leye Reye Lear Rear Lsho Rsho Lelb Relb Lwri Rwri Lhip Rhip Lknee Rknee Lank Rank".split()
TB, TC = [11, 12, 23, 24], [5, 6, 11, 12]
A = {k: [] for k in ("box", "present", "bvis", "bkp", "rsc", "rkp", "clip")}
for f in sorted((B / "v1_rtmw/sns").glob("*.npz")):
    r = np.load(f, allow_pickle=True); b = np.load(B / "v0_pilot/sns_all/features" / f.name, allow_pickle=True)
    A["box"].append(b["box"]); A["present"].append(r["present"]); A["bvis"].append(b["vis"]); A["bkp"].append(b["kp2d"]); A["rsc"].append(r["score"]); A["rkp"].append(r["kp2d"]); A["clip"] += [f.stem] * len(r["present"])
box = np.concatenate(A["box"]); pres = np.concatenate(A["present"]); bvis = np.concatenate(A["bvis"]); bkp = np.concatenate(A["bkp"]); rsc = np.concatenate(A["rsc"]); rkp = np.concatenate(A["rkp"])
h = np.maximum(box[..., 3] - box[..., 1], 1.0); ctr = np.stack([(box[..., 0] + box[..., 2]) / 2, (box[..., 1] + box[..., 3]) / 2], -1)
out = {"person_frames": int(pres.sum()), "people": int(len(pres)), "onnx_sha256": hashlib.sha256((WS / "scand-hst/models/rtmw3d-x.onnx").read_bytes()).hexdigest()}
bt = (bvis[..., TB] >= 0.5).all(-1) & pres
out["torso_valid_blazepose"] = float(bt.sum() / pres.sum())
for thr in (0.3, 0.5, 0.7): out[f"torso_valid_rtmw3d_thr{thr}"] = float(((rsc[..., TC] >= thr).all(-1) & pres).sum() / pres.sum())
rt = (rsc[..., TC] >= 0.5).all(-1) & pres; both = bt & rt
out["torso_valid_both"] = float(both.sum() / pres.sum())
# joint agreement
ag = {}
for n, ib, ic in zip(NAMES, BP, CO):
    ok = pres & (bvis[..., ib] >= 0.5) & (rsc[..., ic] >= 0.5)
    d = np.linalg.norm(bkp[..., ib, :] - rkp[..., ic, :], axis=-1) / h
    ag[n] = {"n": int(ok.sum()), "median_box_height_frac": float(np.median(d[ok])) if ok.any() else None, "p90": float(np.percentile(d[ok], 90)) if ok.any() else None}
out["joint_agreement"] = ag
# jitter on torso joints relative to the box centre
def jit(kp, ib, valid):
    rel = (kp[..., ib, :] - ctr[..., None, :]) / h[..., None, None]; sd = np.abs(rel[:, :-2] - 2 * rel[:, 1:-1] + rel[:, 2:])  # P,T-2,J,2
    ok = valid[:, :-2] & valid[:, 1:-1] & valid[:, 2:]; return sd.mean(-1)[ok[..., None].repeat(len(ib), -1)]
vb = np.stack([bvis[..., j] >= 0.5 for j in TB], -1).all(-1) & pres; vr = rt
common = both
jb = jit(bkp, TB, common); jr = jit(rkp, TC, common)
out["jitter_torso_box_height_units"] = {"blazepose_mean": float(jb.mean()), "rtmw3d_mean": float(jr.mean()), "blazepose_median": float(np.median(jb)), "rtmw3d_median": float(np.median(jr)), "n": int(len(jb))}
json.dump(out, open(WS / "scand-hst/reports/rtmw3d_compare.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "joint_agreement"}, indent=1)); print({k: (v["n"], round(v["median_box_height_frac"], 3)) for k, v in ag.items()})
