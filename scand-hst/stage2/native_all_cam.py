"""OWN-CAMERA windows for the survey people: our YOLO12m + ByteTrack camera track, not the survey's own positions.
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

B = WS / "datasets/scand_stars_aligned"; SRC = B / "v1_stage2/stage2a/sns_native_all"; MIN_STEPS = 3; MAX_RANGE = 30.0; DT_MAX = 0.06; T = 20; P = 21
m = pd.read_csv(SRC / "people.csv"); z = np.load(SRC / "sns_test_v1.npz"); lk = pd.read_csv(B / "v1_stage2b/stage2b/sns_box_link.csv")[["clip", "person", "truth"]]
m = m.merge(lk, on=["clip", "person"], how="left"); m["person"] = m.person.astype(int)
cal = mc._lidar_cal(); cams = {}; feats = {}; rows = []
for q in m.itertuples():
    if not np.isfinite(q.truth): continue
    if q.recording not in cams: cams[q.recording] = pd.read_parquet(mc.BULK / f"rec{q.recording}/camera_people.parquet")
    if q.clip not in feats: feats[q.clip] = np.load(B / f"v0_pilot/sns_all/features/{q.clip}.npz", allow_pickle=True)["bag_ns"].astype(np.int64)
    tr = cams[q.recording]; tr = tr[tr.track == int(q.truth)].sort_values("t_ns"); tq = feats[q.clip]; rob = z["robot"][q.episode]
    if len(tr) == 0: continue
    fr = np.arange(10) * (T - 1) / 9; rx, ry = np.interp(fr, np.arange(T), rob[:, 0]), np.interp(fr, np.arange(T), rob[:, 1]); rth = np.interp(fr, np.arange(T), np.unwrap(rob[:, 2]))
    pts = np.full((10, 2), np.nan)
    for s_, t in enumerate(tq):
        j = int(np.argmin(np.abs(tr.t_ns.values - t)))
        if abs(tr.t_ns.values[j] - t) > DT_MAX * 1e9: continue
        o = tr.iloc[j]
        if o.truncated_bottom: continue
        cx, cy = np.array(backproject(cal, np.array([o.foot_u]), np.array([o.foot_v]))).ravel()
        if not np.isfinite(cx) or np.hypot(cx, cy) > MAX_RANGE: continue   # same 30 m range gate as the training store
        pts[s_] = [rx[s_] + np.cos(rth[s_]) * cx - np.sin(rth[s_]) * cy, ry[s_] + np.sin(rth[s_]) * cx + np.cos(rth[s_]) * cy]
    ok = np.isfinite(pts[:, 0])
    if ok.sum() < MIN_STEPS: continue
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
tab = pd.DataFrame(out).drop(columns=["truth"])
for name, pos, pval in (("sns_native_all", pos_m, pvalid), ("sns_native_all_filled", pos_f, np.repeat(pv[:, :, None], T, 2))):
    O = B / "v1_stage2c/stage2c" / name; O.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(O / "sns_test_v1.npz", robot=z["robot"], pos=pos, person_valid=pv, pos_valid=pval, t_s=z["t_s"], episode=z["episode"]); tab.to_csv(O / "people.csv", index=False)
lab = tab.label.astype(int); print(f"survey people with an own-camera track (>= {MIN_STEPS} of 10 steps): {len(tab)} of {len(m)}; clips {tab['clip'].nunique()}, recordings {tab.recording.nunique()}; robot-action labels", np.bincount(lab, minlength=5).tolist(), "| person-action avoid", int((tab.person_action_label == 0).sum()), "| mean steps", round(tab.cam_steps.mean(), 1))
