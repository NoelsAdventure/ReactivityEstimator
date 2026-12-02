"""FUSED camera + LiDAR (Kalman) windows for the survey people. Cohort = the 157 matcher-linked plus the 52 box-linked people (as the 209 LiDAR set) that have both a camera and a LiDAR track; positions from scand_hst/fuse_tracks.py at the 10 raw step times (past-only read-out, no read-out older than 0.5 s), robot frame at step 0, linear interpolation onto the 20 rows between observed steps. (Original docstring of the own-camera version follows.)

OWN-CAMERA windows for the survey people: our YOLO12m + ByteTrack camera track, not the survey's own positions.
People: survey people whose camera track was confirmed by the survey box (v1_stage2b/stage2b/sns_box_link.csv, column `truth` = camera track id in v1_bulk/rec<N>/camera_people.parquet; IoU 0.4 on 3 or more frames).
For each of the 10 raw steps (Stage 1 features bag_ns) take the track's observation nearest in time (<= 60 ms, as in export_matches.py), back-project the foot point with the lidar-fitted extrinsics (NaN when the
box is cut off at the image bottom), express it in the window frame (robot frame at step 0) with the robot pose at the step's fractional row s*19/9, and interpolate linearly onto the 20 rows between observed steps.
Rows outside the observed span stay NaN (masked set) or hold the end value (filled set). A person needs at least MIN_STEPS observed steps to be kept; the people table is renumbered (slots) accordingly.
Output: v1_stage2c/stage2c/sns_native_all (masked) and sns_native_all_filled, each with sns_test_v1.npz and people.csv (same columns as the survey-native table plus cam_steps). Usage: python stage2/native_all_cam.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scand_hst import match_core as mc
from scand_hst.calib_k import backproject
from common import WS

B = WS / "datasets/scand_stars_aligned"; SRC = B / "v1_stage2/stage2a/sns_native_all"; MIN_STEPS = 5; DT_MAX = 0.06; T = 20; P = 21
m = pd.read_csv(SRC / "people.csv"); z = np.load(SRC / "sns_test_v1.npz"); lk = pd.read_csv(B / "v1_stage2b/stage2b/sns_box_link.csv")[["clip", "person", "truth"]]
m = m.merge(lk, on=["clip", "person"], how="left"); m["person"] = m.person.astype(int)
import json
from scand_hst.fuse_tracks import fused
d0 = pd.read_json(WS / "scand-hst/reports/match_validation_sns_rows.json"); d0["person"] = d0.person.astype(int)
def _st(r):
    if pd.notna(r.camera_assigned) and r.camera_cost <= 3.0 and pd.notna(r.agree):
        if r.camera_margin >= 0.3 and r.agree >= 0.7: return "verified"
        if r.agree >= 0.5: return "probable"
    return "other"
d0["status"] = d0.apply(_st, axis=1); m0 = d0[d0.status.isin(["verified", "probable"]) & d0.lidar_assigned.notna()].copy(); m0["lid"] = m0.lidar_assigned; m0["cam"] = m0.camera_assigned; m0["link"] = "matcher"
bl = pd.read_csv(B / "v1_stage2b/stage2b/sns_box_link.csv"); bl = bl[(bl.agree_box >= 0.7) & ((bl.second_agree < 0.5) | (bl.agree_box - bl.second_agree >= 0.2))]
m1 = d0.merge(bl[["clip", "person", "lidar_box"]], on=["clip", "person"]); m1 = m1[~m1.status.isin(["verified", "probable"])].copy(); m1["lid"] = m1.lidar_box; m1["cam"] = m1.truth; m1["link"] = "box"
cohort = pd.concat([m0[["clip", "person", "lid", "cam", "link"]], m1[["clip", "person", "lid", "cam", "link"]]]); m = m.drop(columns=["truth"], errors="ignore").merge(cohort, on=["clip", "person"], how="inner")
rows = []
for q in m.itertuples():
    rw = pd.read_parquet(B / f"v0_pilot/sns_all/rows/{q.clip}.parquet"); tq = np.sort(rw.bag_ns.unique()).astype(np.int64)
    if len(tq) != 10: continue
    x_, y_, a_ = mc.pose_at(int(q.recording), tq.astype(float)); c0, s0 = np.cos(a_[0]), np.sin(a_[0])
    xy, nc, nl = fused(int(q.recording), q.cam, q.lid, tq); ok = np.isfinite(xy[:, 0])
    if ok.sum() < MIN_STEPS: continue
    o = xy - [x_[0], y_[0]]; pts = np.stack([c0 * o[:, 0] + s0 * o[:, 1], -s0 * o[:, 0] + c0 * o[:, 1]], 1); fr = np.arange(10) * (T - 1) / 9
    rows.append((q, fr[ok], pts[ok], int(ok.sum())))


def heading(xy):
    th = np.zeros(len(xy)); last = 0.0
    for k in range(len(xy)):
        a, b = max(0, k - 2), min(len(xy) - 1, k + 2); d = xy[b] - xy[a]
        if np.linalg.norm(d) >= 0.1: last = np.arctan2(d[1], d[0])
        th[k] = last
    return th


E = len(z["robot"]); pos_m = np.full((E, P, T, 3), np.nan, np.float32); pos_f = pos_m.copy(); pv = np.zeros((E, P), bool); pvalid = np.zeros((E, P, T), bool); cnt = np.zeros(E, int); out = []
for q, fr, pts, n in rows:
    e = q.episode; k = cnt[e]; cnt[e] += 1; r_ = np.arange(T); inside = (r_ >= fr.min() - 1e-9) & (r_ <= fr.max() + 1e-9)
    xy = np.stack([np.interp(r_, fr, pts[:, 0]), np.interp(r_, fr, pts[:, 1])], 1); hd = heading(xy)
    pos_f[e, k] = np.concatenate([xy, hd[:, None]], 1); pos_m[e, k] = pos_f[e, k]; pos_m[e, k][~inside] = np.nan; pv[e, k] = True; pvalid[e, k] = inside
    d = q._asdict(); d.pop("Index"); d["slot"] = int(k); d["cam_steps"] = n; out.append(d)
tab = pd.DataFrame(out).drop(columns=["truth", "cam", "lid"], errors="ignore")
for name, pos, pval in (("sns_native_all", pos_m, pvalid), ("sns_native_all_filled", pos_f, np.repeat(pv[:, :, None], T, 2))):
    O = B / "v1_stage2f/stage2f" / name; O.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(O / "sns_test_v1.npz", robot=z["robot"], pos=pos, person_valid=pv, pos_valid=pval, t_s=z["t_s"], episode=z["episode"]); tab.to_csv(O / "people.csv", index=False)
lab = tab.label.astype(int); print(f"survey people with a fused camera+LiDAR track (>= {MIN_STEPS} of 10 steps): {len(tab)} of {len(m)}; clips {tab['clip'].nunique()}, recordings {tab.recording.nunique()}; robot-action labels", np.bincount(lab, minlength=5).tolist(), "| person-action avoid", int((tab.person_action_label == 0).sum()), "| mean steps", round(tab.cam_steps.mean(), 1))
