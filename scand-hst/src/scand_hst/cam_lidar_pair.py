"""Pair every YOLO12m+ByteTrack camera track with a LiDAR (VoxelNeXt, re-tracked) track ONCE, using only synchronized frames and IMAGE-SPACE overlap (no bearing / range terms, so the pairing does not prefer any position method).
Frame level: camera frame (every 3rd image, box height >= 80 px) and the LiDAR scan nearest in time (|dt| <= 50 ms; scores >= 0.3, detections of confirmed Kalman tracks only). Each LiDAR detection is turned into a person-sized image box
(unify_review_set.proj_box: ground to 1.7 m, 0.6 m wide, refit calibration with camera offset) and matched one-to-one (Hungarian on 1 - IoU) with the YOLO boxes; a frame match needs IoU >= IOU_MIN.
Track level: a camera track is paired with the LiDAR track holding most of its frame matches if it has >= 5 matches, those matches are >= 50% of the camera track's frames that had any match and the best track has >= 2x the matches of the second best. One pair per camera track; a LiDAR track may be reused only if its camera tracks do not overlap in time.
Output datasets/scand_stars_aligned/v1_camlidar/rec<N>/{frame_matches.parquet, pairs.parquet}; the observation table (each paired frame match, with both positions in odom and robot frames) is built by cam_lidar_compare.py.
Usage: python -m scand_hst.cam_lidar_pair [--recordings 25 63] """
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
from . import match_core as mc
from . import unify_assoc as A
from .unify_review_set import proj_box

OUTD = A.UNI.parent / "v1_camlidar"; IOU_MIN = 0.3; DT_MAX = 50e6; MIN_MATCH = 5; MIN_FRAC = 0.5; RATIO = 2.0


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1]); x1, y1 = min(a[2], b[2]), min(a[3], b[3]); i = max(0, x1 - x0) * max(0, y1 - y0); u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i; return i / u if u > 0 else 0.0


def run(rec, cal):
    d = A.BULK / f"rec{rec}"; cam = pd.read_parquet(d / "camera_people.parquet"); cam["cam_row"] = np.arange(len(cam))
    if "y1" not in cam: return pd.DataFrame(), pd.DataFrame()   # recording without any camera detections
    cam = cam[(cam.y1 - cam.y0) >= 80]
    det = pd.read_parquet(d / "lidar_det.parquet"); det["det_row"] = np.arange(len(det)); kf = pd.read_parquet(A.UNI / f"rec{rec}/lidar_kf_obs.parquet")[["det_row", "kf_track", "confirmed_final"]]
    det = det.merge(kf, on="det_row", how="inner"); det = det[(det.score >= 0.3) & det.confirmed_final.astype(bool)]
    if not len(det) or not len(cam): return pd.DataFrame(), pd.DataFrame()
    st = det.groupby("scan").t_ns.first().sort_index(); tt = st.values; ss = st.index.values; by = {s: g for s, g in det.groupby("scan")}; rows = []
    for fr, g in cam.groupby("frame"):
        t = int(g.t_ns.iloc[0]); j = int(np.argmin(np.abs(tt - t)))
        if abs(tt[j] - t) > DT_MAX: continue
        s = by[ss[j]]; xr, yr = A.to_robot(rec, t, s.ox.values, s.oy.values); pb = [proj_box(cal, float(a), float(b)) for a, b in zip(xr, yr)]; ok = [i for i, p in enumerate(pb) if p is not None]
        if not ok: continue
        M = np.zeros((len(g), len(ok)))
        for a, (_, c) in enumerate(g.iterrows()):
            for b, i in enumerate(ok): M[a, b] = iou((c.x0, c.y0, c.x1, c.y1), pb[i])
        ri, ci = linear_sum_assignment(-M)
        for a, b in zip(ri, ci):
            if M[a, b] >= IOU_MIN:
                c = g.iloc[a]; i = ok[b]; rows.append((fr, int(c.cam_row), int(c.track), int(s.det_row.values[i]), int(s.kf_track.values[i]), float(M[a, b]), (tt[j] - t) / 1e6, int(t), float(s.ox.values[i]), float(s.oy.values[i]), float(xr[i]), float(yr[i])))
    fm = pd.DataFrame(rows, columns=["frame", "cam_row", "cam_track", "det_row", "lidar_track", "iou", "dt_ms", "t_ns", "lid_ox", "lid_oy", "lid_xr", "lid_yr"])
    if not len(fm): return fm, pd.DataFrame()
    nfr = fm.groupby("cam_track").frame.nunique().rename("n_frames_matched"); g = fm.groupby(["cam_track", "lidar_track"]).agg(n_match=("frame", "size"), mean_iou=("iou", "mean"), t0=("t_ns", "min"), t1=("t_ns", "max")).reset_index().merge(nfr, on="cam_track")
    g["frac"] = g.n_match / g.n_frames_matched; pairs = []
    for c, grp in g.groupby("cam_track"):
        grp = grp.sort_values("n_match", ascending=False); b = grp.iloc[0]; sec = grp.iloc[1].n_match if len(grp) > 1 else 0
        if b.n_match >= MIN_MATCH and b.frac >= MIN_FRAC and b.n_match >= RATIO * sec: pairs.append(dict(b, second_n=int(sec)))
    pr = pd.DataFrame(pairs)
    if len(pr):   # drop a LiDAR track that two time-overlapping camera tracks both claim: keep the one with more matches
        keep = []
        for l, grp in pr.sort_values("n_match", ascending=False).groupby("lidar_track"):
            sel = []
            for _, r in grp.iterrows():
                if all(r.t1 < q.t0 or q.t1 < r.t0 for q in sel): sel.append(r)
            keep += sel
        pr = pd.DataFrame(keep)
    return fm, pr


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--recordings", type=int, nargs="*"); a = ap.parse_args(); cal = A.calibration_refit(); recs = a.recordings or sorted(int(p.name[3:]) for p in A.BULK.glob("rec*") if (A.UNI / p.name / "lidar_kf_obs.parquet").exists()); tot = [0, 0, 0]
    for rec in recs:
        fm, pr = run(rec, cal)
        if not len(fm): print(f"rec {rec}: no frame matches", flush=True); continue
        o = OUTD / f"rec{rec}"; o.mkdir(parents=True, exist_ok=True); fm.to_parquet(o / "frame_matches.parquet"); pr.to_parquet(o / "pairs.parquet")
        n_obs = int(fm.merge(pr[["cam_track", "lidar_track"]], on=["cam_track", "lidar_track"]).shape[0]) if len(pr) else 0; tot = [tot[0] + len(fm), tot[1] + len(pr), tot[2] + n_obs]; print(f"rec {rec}: frame matches {len(fm)}, paired tracks {len(pr)}, paired observations {n_obs}", flush=True)
    print("TOTAL frame matches", tot[0], "paired tracks", tot[1], "paired observations", tot[2])
