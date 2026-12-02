"""Confidence-threshold sweep of three LiDAR detectors on the 60 SNS clips: VoxelNeXt (cached), CODa-16 PV-RCNN, CenterPoint-PointPillar (same scans, same image-overlap pairing, same Kalman tracker).
Per detector and threshold: SNS person-frames matched; matched under a CHANCE CONTROL (the same SNS boxes mirrored left-right, which cannot belong to a real detection of the same person, so this estimates accidental pairing); the 203 frames missed by VoxelNeXt AND CODa at score 0.3 that the
detector recovers (and the control); and, among the 281 people with >= 5 SNS boxes, how many get >= 5 matched frames under ONE tracker id (tracker run per clip on that detector's detections at that threshold).
Output reports/cam_lidar/coda/sns_sweep.json/.md, per-frame flags sns_sweep_frames.parquet.   Usage: python -m scand_hst.sns_lidar_sweep"""
import json
import numpy as np, pandas as pd
from . import match_core as mc, unify_assoc as A
from .lidar_det_compare import pair, vox_dets, REP, track
from .sns_lidar_coverage import sns_boxes

THRS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]; DETS = ["vox", "coda", "cp"]


def dets_for(name, clip, rec, g, store):
    lo, hi = g.t_ns.min() - 400_000_000, g.t_ns.max() + 400_000_000
    if name == "vox":
        if rec not in store.setdefault("vox", {}): store["vox"][rec] = pd.read_parquet(A.BULK / f"rec{rec}/lidar_det.parquet")   # whole recording; clips are cut by time below
        v = store["vox"][rec]; return v[(v.t_ns >= lo) & (v.t_ns <= hi)].copy()
    if name not in store: 
        d = pd.read_parquet(REP / ("coda16_sns_clips.parquet" if name == "coda" else "centerpoint_pp_sns_clips.parquet")); store[name] = d[d.cls == ("Pedestrian" if name == "coda" else "pedestrian")]
    c = store[name]; c = c[c["clip"] == clip].copy(); x, y, a = mc.pose_at(rec, c.t_ns.values.astype(float)); xv, yv = (c.x, c.y) if name == "coda" else (c.bx, c.by)
    c["ox"] = x + np.cos(a) * xv - np.sin(a) * yv; c["oy"] = y + np.sin(a) * xv + np.cos(a) * yv; return c


def main():
    cal = A.calibration_refit(); refs = sns_boxes(); store = {}; mir = refs.copy(); mir["x0"], mir["x1"] = 1280 - refs.x1, 1280 - refs.x0; elig = refs.groupby(["clip", "person"]).size(); elig = set(elig[elig >= 5].index); res = {}; frames = refs[["clip", "person", "tid", "step", "x0", "y0", "x1", "y1", "t_ns"]].copy()
    for name in DETS:
        for thr in THRS:
            got, ctl = set(), set(); per = {}; per_ctl = {}
            for clip, g in refs.groupby("clip"):
                rec = int(clip.split("_")[0]); d = dets_for(name, clip, rec, g, store); d = d[d.score >= thr].reset_index(drop=True)
                if not len(d): continue
                kf, cf = track(d); d["kf_track"] = kf; p = pair(rec, g, d, cal); got |= set(p.cam_row)
                m = p.merge(g[["cam_row", "person"]], on="cam_row").assign(kf=lambda x: kf[x.det_idx.astype(int).values])
                for person, mm in m.groupby("person"): per[(clip, person)] = int(mm.kf.value_counts().iloc[0])
                pc = pair(rec, mir[mir["clip"] == clip], d, cal); ctl |= set(pc.cam_row)
            frames[f"{name}_{thr}"] = refs.cam_row.isin(got).values; frames[f"{name}_{thr}_ctl"] = refs.cam_row.isin(ctl).values
            res[f"{name}_{thr}"] = dict(frames=len(got), control_frames=len(ctl), people_ge5_single_id=sum(1 for k in elig if per.get(k, 0) >= 5))
            print(name, thr, res[f"{name}_{thr}"], flush=True)
    J = ~(frames["vox_0.3"] | frames["coda_0.3"]); res["joint_missed_frames"] = int(J.sum()); res["eligible_people"] = len(elig)
    for name in DETS:
        for thr in THRS: res[f"{name}_{thr}"].update(recovers_joint_missed=int((frames[f"{name}_{thr}"] & J).sum()), control_recovers_joint_missed=int((frames[f"{name}_{thr}_ctl"] & J).sum()))
    (REP / "sns_sweep.json").write_text(json.dumps(res, indent=1)); frames.to_parquet(REP / "sns_sweep_frames.parquet")
    L = [f"SNS person-frames {len(refs)}; jointly missed by VoxelNeXt and CODa at 0.3: {int(J.sum())}; eligible people (>=5 SNS boxes): {len(elig)}", "", "| detector | thr | frames matched (control) | recovers of the jointly missed (control) | people with >=5 matched frames under ONE track id (of 281) |", "|---|---|---|---|---|"]
    for name in DETS:
        for thr in THRS: r = res[f"{name}_{thr}"]; L.append(f"| {name} | {thr} | {r['frames']} ({r['control_frames']}) | {r['recovers_joint_missed']} ({r['control_recovers_joint_missed']}) | {r['people_ge5_single_id']} |")
    (REP / "sns_sweep.md").write_text("\n".join(L)); print("\n".join(L))


if __name__ == "__main__": main()
