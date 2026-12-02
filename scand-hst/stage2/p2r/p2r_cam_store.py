"""Stage 2C stores: the same STARS windows, but each matched person's trajectory is OUR OWN CAMERA position (YOLO12m + ByteTrack box, foot point back-projected on the ground plane with the lidar-fitted
extrinsics; v1_match/person_frame_alignment.parquet cam_x_lidarcal / cam_y_lidarcal, robot frame at the camera frame time, NaN when the box is cut off at the bottom).
Foot points farther than MAX_RANGE = 30 m from the robot are treated as missing (the released and LiDAR stores top out at 28 to 44 m; one unbounded back-projection reached 1,840 m).
Cohort: people with status verified or probable and at least MIN_ROWS of the 20 rows observed (no extrapolation). Window frame = robot frame at row 0: p_window[r] = robot_xy[r] + R(robot_heading[r]) cam_xy[r].
Two stores with identical people and splits (inherited from the full store):
  v1_stage2c         masked   - positions stay NaN (pos_valid False) where the camera has no observation (hybrid only: it masks missing steps)
  v1_stage2c_filled  filled   - internal gaps linearly interpolated, ends held (what STARS's own pipeline does to completed tracks); needed by STARS, which cannot mask. Filled rows are flagged in fill_mask.npy.
Heading: direction of motion over +-2 rows, held when the displacement is under 0.1 m (same rule as the lidar store). Rule-v2 avoid labels (rows 0..9) are computed on the filled positions for both.
Usage: python stage2/p2r/p2r_cam_store.py"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(_SELF.parents[1]))
from common import WS, load_store
from p2r_data import rule_v2

B = WS / "datasets/scand_stars_aligned"; MIN_ROWS = 10; MAX_RANGE = 30.0; T = 20; P = 21; CL = ["avoid", "follow", "overtake", "yield", "not_consider"]
full = load_store(); ep_full = pd.read_parquet(B / "v1_stage2/episodes.parquet"); row_of = {e: i for i, e in enumerate(full["episode"])}
d = pd.read_parquet(B / "v1_match/person_frame_alignment.parquet", columns=["episode", "person", "row", "match_status", "present", "cam_x_lidarcal", "cam_y_lidarcal"])
pm = pd.read_parquet(B / "v1_match/person_matches.parquet", columns=["episode", "person", "label"]); lab_of = {(r.episode, int(r.person)): r.label for r in pm.itertuples()}


def heading(xy):
    th = np.zeros(len(xy)); last = 0.0
    for k in range(len(xy)):
        a, b = max(0, k - 2), min(len(xy) - 1, k + 2); dd = xy[b] - xy[a]
        if np.linalg.norm(dd) >= 0.1: last = np.arctan2(dd[1], dd[0])
        th[k] = last
    return th


keep = []; stats = {"people_aligned": 0, "too_few_rows": 0, "ok": 0}
for (e, p), g in d.groupby(["episode", "person"]):
    stats["people_aligned"] += 1
    if e not in row_of: continue
    g = g.sort_values("row"); ok = (g.present & g.cam_x_lidarcal.notna()).values; ok &= np.hypot(g.cam_x_lidarcal.fillna(1e9).values, g.cam_y_lidarcal.fillna(1e9).values) <= MAX_RANGE   # range gate: foot points near the horizon back-project to absurd ranges (max 1,840 m before the gate)
    if len(g) != T or ok.sum() < MIN_ROWS: stats["too_few_rows"] += 1; continue
    i = row_of[e]; rob = full["robot"][i]; c, s = np.cos(rob[:, 2]), np.sin(rob[:, 2]); cx, cy = g.cam_x_lidarcal.values, g.cam_y_lidarcal.values
    xy = np.stack([rob[:, 0] + c * cx - s * cy, rob[:, 1] + s * cx + c * cy], 1); xy[~ok] = np.nan
    r_ = np.arange(T); fx = np.interp(r_, r_[ok], xy[ok, 0]); fy = np.interp(r_, r_[ok], xy[ok, 1]); filled = np.stack([fx, fy], 1)   # np.interp holds the ends
    keep.append((e, i, int(p), xy, filled, ok, g.match_status.iloc[0], lab_of.get((e, int(p)), "not_consider"))); stats["ok"] += 1
eps = sorted({k[0] for k in keep}); idx = {e: n for n, e in enumerate(eps)}; N = len(eps); src = np.array([row_of[e] for e in eps])
pos_m = np.full((N, P, T, 3), np.nan, np.float32); pos_f = pos_m.copy(); pv = np.zeros((N, P), bool); pvalid = np.zeros((N, P, T), bool); pid = np.full((N, P), -1, np.int64); lab = np.full((N, P), -1, np.int8); fm = np.zeros((N, P, T), bool); cnt = np.zeros(N, int); rows = []
for e, i, p, xy, filled, ok, st, lb in keep:
    n = idx[e]; k = cnt[n]
    if k >= P: continue
    cnt[n] += 1; hd = heading(filled); pos_f[n, k] = np.concatenate([filled, hd[:, None]], 1); pos_m[n, k, :, :2] = xy; pos_m[n, k, :, 2] = hd; pos_m[n, k][~ok] = np.nan
    pv[n, k] = True; pvalid[n, k] = ok; fm[n, k] = ~ok; pid[n, k] = p; lab[n, k] = CL.index(lb); rows.append({"episode": e, "row": n, "slot": k, "person": p, "status": st, "released_label": lb, "rows_observed": int(ok.sum())})
base = {k: full[k][src] for k in ("episode", "recording", "robot", "t_s", "time_measured")}
epd = ep_full.iloc[src].reset_index(drop=True); rule = rule_v2(base["robot"][:, None, :10, :2], pos_f[:, :, :10, :2]) & pv
for name, pos, pval in (("v1_stage2c", pos_m, pvalid), ("v1_stage2c_filled", pos_f, np.repeat(pv[:, :, None], T, 2))):
    O = B / name; O.mkdir(exist_ok=True)
    np.savez_compressed(O / "stage2_v1.npz", **base, pos=pos, pos_valid=pval, person_valid=pv, person_id=pid, label=lab)
    epd.to_parquet(O / "episodes.parquet"); np.save(O / "rule_v2.npy", rule); np.save(O / "fill_mask.npy", fm); pd.DataFrame(rows).to_csv(O / "people.csv", index=False)
    tr = epd.controlled_split.eq("train").values; v = pv[tr][..., None] & np.ones((1, 1, T), bool); xy_ = pos[tr][..., :2][np.broadcast_to(v, pos[tr].shape[:3])]; xy_ = xy_[np.isfinite(xy_).all(1)]
    (O / "norm_controlled.json").write_text(json.dumps({"fit_on": "controlled train only (own-camera store)", "n_episodes": int(tr.sum()), "pos_xy_mean": xy_.mean(0).tolist(), "pos_xy_std": xy_.std(0).tolist()}, indent=1))
print(stats, "episodes", N, "people", int(pv.sum()), "split people", {s: int(pv[epd.controlled_split.eq(s).values].sum()) for s in ("train", "dev", "test")}, "mean observed rows", np.mean([r["rows_observed"] for r in rows]).round(1))
