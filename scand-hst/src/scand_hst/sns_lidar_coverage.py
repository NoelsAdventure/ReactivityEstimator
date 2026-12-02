"""How many of the 2,683 released SNS person-frames (399 people, 10-step clips) have a LiDAR detection, for VoxelNeXt (cached v1_bulk) and CODa-16 PV-RCNN (coda_detect on the clips' scans).
SNS box (bag frame matched by pixels, bag time = rows bag_ns + dt_ms) <-> detection of the nearest scan (<= 50 ms) by the same image-overlap rule as the other comparisons (person-sized projected box, one-to-one Hungarian over the clip frame's SNS boxes, IoU >= 0.3).
Subcommands: windows -> v1_lidarcmp/sns_windows.json ; cover -> reports/cam_lidar/coda/sns_coverage.json/.md
Usage: python -m scand_hst.sns_lidar_coverage windows|cover"""
import json, sys
import numpy as np, pandas as pd
from . import match_core as mc, unify_assoc as A
from .sns_det_refs import OUT as DET, DATA
from .lidar_det_compare import pair, vox_dets, REP, track

B = DET.parents[2] / "datasets/scand_stars_aligned/v0_pilot/sns_all/rows"; WJ = A.UNI.parent / "v1_lidarcmp/sns_windows.json"


def step_times():
    m = pd.read_csv(DET / "bagframes/match.csv"); out = {}
    for clip, g in m.groupby("clip"):
        t0 = np.sort(pd.read_parquet(B / f"{clip}.parquet").bag_ns.unique()).astype(np.int64); out[clip] = t0 + np.round(g.sort_values("step").dt_ms.values * 1e6).astype(np.int64)
    return out


def windows():
    st = step_times(); w = [dict(clip=c, rec=int(c.split("_")[0]), t0=int(t.min()) - 300_000_000, t1=int(t.max()) + 300_000_000) for c, t in st.items()]; WJ.parent.mkdir(exist_ok=True, parents=True); WJ.write_text(json.dumps(w)); print(len(w), "windows")


def sns_boxes():
    r = pd.read_csv(DET / "refs.csv"); st = step_times(); r["t_ns"] = [int(st[c][s]) for c, s in zip(r["clip"], r.step)]; r["frame"] = r["clip"] + ":" + r.step.astype(str); r["cam_row"] = np.arange(len(r)); return r


def cover():
    cal = A.calibration_refit(); refs = sns_boxes(); res = {}; rows = []
    cd = pd.read_parquet(REP / "coda16_sns_clips.parquet"); cd = cd[cd.cls == "Pedestrian"]
    for thr in (0.3, 0.5):
        got = {"vox": set(), "coda": set()}
        for clip, g in refs.groupby("clip"):
            rec = int(clip.split("_")[0]); ev = g.copy()
            v = vox_dets(rec, int(g.t_ns.min()) - 400_000_000); v = v[(v.t_ns >= g.t_ns.min() - 400_000_000) & (v.t_ns <= g.t_ns.max() + 400_000_000) & (v.score >= thr)].reset_index(drop=True)
            c = cd[(cd["clip"] == clip) & (cd.score >= thr)].copy().reset_index(drop=True)
            x, y, a = mc.pose_at(rec, c.t_ns.values.astype(float)); c["ox"] = x + np.cos(a) * c.x - np.sin(a) * c.y; c["oy"] = y + np.sin(a) * c.x + np.cos(a) * c.y
            for name, d in (("vox", v), ("coda", c)):
                if len(d): p = pair(rec, ev, d, cal); got[name] |= set(p.cam_row)
        refs[f"vox_{thr}"] = refs.cam_row.isin(got["vox"]); refs[f"coda_{thr}"] = refs.cam_row.isin(got["coda"]); n = len(refs)
        per = refs.groupby(["clip", "person"]); r = {}
        for name in ("vox", "coda"):
            f = refs[f"{name}_{thr}"]; pm = per[f"{name}_{thr}"].sum(); r[name] = dict(person_frames=int(f.sum()), lost=int(n - f.sum()), people_any=int((pm >= 1).sum()), people_ge5=int((pm >= 5).sum()))
        both, only_v, only_c = refs[f"vox_{thr}"] & refs[f"coda_{thr}"], refs[f"vox_{thr}"] & ~refs[f"coda_{thr}"], ~refs[f"vox_{thr}"] & refs[f"coda_{thr}"]
        r.update(both=int(both.sum()), only_vox=int(only_v.sum()), only_coda=int(only_c.sum()), neither=int((~refs[f"vox_{thr}"] & ~refs[f"coda_{thr}"]).sum()), either=int((refs[f"vox_{thr}"] | refs[f"coda_{thr}"]).sum())); res[str(thr)] = r
    nb = refs.groupby(["clip", "person"]).size(); res["sns"] = dict(slots=int(refs["clip"].nunique() * 0 + 399 * 10), person_frames=int(len(refs)), people=int(len(nb)), people_ge5_boxes=int((nb >= 5).sum()))
    (REP / "sns_coverage.json").write_text(json.dumps(res, indent=1)); refs.drop(columns=["cam_row"]).to_csv(REP / "sns_lidar_coverage_per_frame.csv", index=False); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"windows": windows, "cover": cover}[sys.argv[1]]()
