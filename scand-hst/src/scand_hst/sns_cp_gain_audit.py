"""For every SNS person-frame that CenterPoint pairs but VoxelNeXt AND CODa did not at 0.3 (the 'jointly missed'), check whether VoxelNeXt or CODa actually had a detection (score >= 0.3) within 0.75 m of the CenterPoint detection at the nearest scan.
If yes the frame was not missed by detection; the pairing rule (projected-box IoU >= 0.3 + one-to-one Hungarian) failed for that detector, so it is not a CenterPoint gain. 'Independent gain' = no such VoxelNeXt/CODa detection AND the paired CenterPoint position is >= 2.5 m from the robot (closer boxes project to degenerate boxes and cannot be verified).
Usage: python -m scand_hst.sns_cp_gain_audit"""
import json
import numpy as np, pandas as pd
from . import unify_assoc as A
from .lidar_det_compare import pair, REP
from .sns_lidar_coverage import sns_boxes
from .sns_lidar_sweep import dets_for

cal = A.calibration_refit(); refs = sns_boxes(); fr = pd.read_parquet(REP / "sns_sweep_frames.parquet"); J = ~(fr["vox_0.3"] | fr["coda_0.3"]); store = {}; out = {}
for thr in (0.1, 0.3, 0.5):
    rec_idx = np.where((fr[f"cp_{thr}"] & J).values)[0]; rows = []
    for clip, g in refs.iloc[rec_idx].groupby("clip"):
        rec = int(clip.split("_")[0]); gg = refs[refs["clip"] == clip]; d = dets_for("cp", clip, rec, gg, store); d = d[d.score >= thr].reset_index(drop=True); p = pair(rec, gg, d, cal).set_index("cam_row")
        dn = {n: dets_for(n, clip, rec, gg, store) for n in ("vox", "coda")}
        for cr in g.cam_row:
            q = p.loc[cr]; det = d.loc[int(q.det_idx)]; row = dict(cam_row=int(cr), cp_range=float(np.hypot(q.lid_xr, q.lid_yr)), cp_score=float(det.score))
            for n in ("vox", "coda"):
                x = dn[n]; x = x[(x.t_ns - det.t_ns).abs() <= 50e6]; x = x[(x.t_ns - det.t_ns).abs() == (x.t_ns - det.t_ns).abs().min()] if len(x) else x
                dist = np.hypot(x.ox.values - det.ox, x.oy.values - det.oy) if len(x) else np.array([99.0]); sc = x.score.values if len(x) else np.array([0.0]); row[f"{n}_hit"] = bool(((dist <= 0.75) & (sc >= 0.3)).any()); row[f"{n}_any_hit"] = bool(((dist <= 0.75)).any())
            rows.append(row)
    a = pd.DataFrame(rows); already = a.vox_hit | a.coda_hit; indep = ~already & (a.cp_range >= 2.5)
    out[str(thr)] = dict(cp_recovers_joint_missed=len(a), already_detected_by_vox_or_coda=int(already.sum()), no_vox_coda_detection_ge0_3=int((~already).sum()), independent_gain_range_ge2_5m=int(indep.sum()), no_detection_but_closer_than_2_5m=int((~already & (a.cp_range < 2.5)).sum()))
    a.to_csv(REP / f"cp_gain_audit_thr{thr}.csv", index=False); print(thr, out[str(thr)])
(REP / "cp_gain_audit.json").write_text(json.dumps(out, indent=1))
