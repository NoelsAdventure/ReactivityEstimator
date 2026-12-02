"""Per SNS person-frame, every position source in the clip's step-0 robot frame: SNS (released), foot point on the SNS box, HMR2.0b on the SNS box, cached YOLO+ByteTrack (where it joins), VoxelNeXt and CODa-16 detections paired to the SNS box by image overlap (score >= 0.3), plus the robot pose per step.
Output reports/dataset_compare/positions_all.csv.  Usage: python -m scand_hst.dataset_compare_prep"""
import numpy as np, pandas as pd
from . import match_core as mc, unify_assoc as A
from .sns_pos_compare import to_frame0
from .sns_pos_calib import prep
from .sns_lidar_coverage import sns_boxes
from .sns_lidar_sweep import dets_for
from .lidar_det_compare import pair
from .sns_det_refs import OUT as DET

obs = pd.read_csv(DET.parent / "sns_pos/observations.csv"); refs = sns_boxes(); cal = A.calibration_refit()
d0, pose, r0 = prep(); ref = {c: r0[d0.index[d0["clip"] == c][0]] for c in d0["clip"].unique()}
key = ["clip", "tid", "step"]; df = obs.merge(refs[key + ["cam_row"]], on=key, how="left"); store = {}
for name in ("vox", "coda"): df[f"{name}_x"], df[f"{name}_y"] = np.nan, np.nan
for clip, g in refs.groupby("clip"):
    rec = int(clip.split("_")[0])
    for name in ("vox", "coda"):
        d = dets_for(name, clip, rec, g, store); d = d[d.score >= 0.3].reset_index(drop=True)
        if not len(d): continue
        p = pair(rec, g, d, cal)
        if not len(p): continue
        m = p.merge(g[["cam_row", "t_ns", "tid", "step"]], on="cam_row"); xy = to_frame0(rec, m.t_ns.values, m[["lid_xr", "lid_yr"]].values, ref[clip])
        for (t, s), (x, y) in zip(zip(m.tid, m.step), xy): df.loc[(df["clip"] == clip) & (df.tid == t) & (df.step == s), [f"{name}_x", f"{name}_y"]] = x, y
rx, ry, ry_ = [], [], []
for r in df.itertuples():
    rec = int(r.clip.split("_")[0]); p = to_frame0(rec, np.array([r.t_ns]), np.zeros((1, 2)), ref[r.clip])[0]; rx.append(p[0]); ry.append(p[1])
df["rob_x"], df["rob_y"] = rx, ry
df.drop(columns=["cam_row"]).to_csv(DET.parent / "dataset_compare/positions_all.csv", index=False); print(len(df), {n: int(df[f"{n}_x"].notna().sum()) for n in ("fp", "hmr2", "yolo", "vox", "coda")}, df["clip"].nunique(), "clips")
