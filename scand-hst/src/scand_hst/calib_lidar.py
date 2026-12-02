"""Step M7: refit the front-camera ground-plane extrinsics (height, pitch, yaw) against lidar instead of PHALP.

The first fit (`calib_k`) used SocialNav-SUB PHALP positions, and lidar disagrees with it by 1.6-2.2 m in range. Here the
reference is the VoxelNeXt boxes. Pairs are unambiguous: one camera person and one lidar box (score >= 0.3, 2-15 m) within
6 degrees of bearing of each other, closest within 2.5 degrees, camera frame and lidar scan <= 60 ms apart, foot not cut off.
Recordings are split by parity of their number: fit on one half, report error on the other. Variant B adds a camera offset
(forward dx, left dy) from the lidar origin as a diagnostic: a physically sensible mount has |dx| <~ 0.3 m.
Lidar is not ground truth, so the PHALP-fitted and lidar-fitted models are both kept; `validate_sns` decides which matches better.

Output: reports/camera_calibration_lidar.json    Usage: python -m scand_hst.calib_lidar
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .calib_k import backproject

ROOT = Path(__file__).resolve().parents[3]
BULK = ROOT / "datasets/scand_stars_aligned/v1_bulk"
OLD = (1.1917991898348426, 0.02318933585221681, -0.0009516547484325379)
DEG = np.pi / 180


def pairs(rec):
    cam = pd.read_parquet(BULK / f"rec{rec}/camera_people.parquet")
    if "t_ns" not in cam:  # bag without a front camera
        return []
    cam = cam[cam.position_valid & ~cam.truncated_bottom]
    det = pd.read_parquet(BULK / f"rec{rec}/lidar_det.parquet", columns=["t_ns", "score", "bx", "by"])
    det = det[(det.score >= 0.3) & (np.hypot(det.bx, det.by).between(2, 15))]
    if cam.empty or det.empty:
        return []
    by = {t: g for t, g in det.groupby("t_ns")}
    st = np.array(sorted(by))
    out = []
    for t, g in cam.groupby("t_ns"):
        j = int(np.argmin(np.abs(st - t)))
        if abs(st[j] - t) > 6e7:
            continue
        L = by[st[j]]
        bl = np.arctan2(L.by.values, L.bx.values)
        bc = np.arctan2(g.ry.values, g.rx.values)
        D = np.abs(bc[:, None] - bl[None])
        for a in range(len(g)):
            near_l = np.where(D[a] < 6 * DEG)[0]
            near_c = np.where(D[:, near_l[0]] < 6 * DEG)[0] if len(near_l) == 1 else []
            if len(near_l) == 1 and len(near_c) == 1 and D[a, near_l[0]] < 2.5 * DEG:
                r = g.iloc[a]
                out.append((rec, r.foot_u, r.foot_v, L.bx.values[near_l[0]], L.by.values[near_l[0]]))
    return out


def fit(P, offsets=False):
    u, v, lx, ly = (P[:, i] for i in range(1, 5))

    def res(q):
        x, y = backproject((q[0], q[1], q[2]), u, v)
        if offsets:
            x, y = x + q[3], y + q[4]
        return np.r_[x - lx, y - ly]

    q0 = list(OLD) + ([0.0, 0.0] if offsets else [])
    s = least_squares(res, q0, loss="soft_l1", f_scale=0.5)
    return s.x


def err(P, q):
    x, y = backproject((q[0], q[1], q[2]), P[:, 1], P[:, 2])
    if len(q) > 3:
        x, y = x + q[3], y + q[4]
    d = np.hypot(x - P[:, 3], y - P[:, 4])
    r = np.hypot(x, y) - np.hypot(P[:, 3], P[:, 4])
    return {"median_m": float(np.median(d)), "p90_m": float(np.percentile(d, 90)), "range_bias_median_m": float(np.median(r))}


def main():
    recs = sorted(int(p.name[3:]) for p in BULK.glob("rec*") if (p / "camera_people.parquet").exists())
    P = []
    for r in recs:
        P += pairs(r)
    P = np.array(P, float)
    print(len(P), "pairs from", len(set(P[:, 0])), "recordings")
    tr, te = P[P[:, 0] % 2 == 0], P[P[:, 0] % 2 == 1]
    res = {"n_pairs": int(len(P)), "n_recordings": int(len(set(P[:, 0])))}
    for name, off in (("A_height_pitch_yaw", False), ("B_plus_offset", True)):
        q = fit(tr, off)
        qa = fit(te, off)
        res[name] = {"params_fit_on_even": q.tolist(), "heldout_odd": err(te, q), "params_fit_on_odd": qa.tolist(), "heldout_even": err(tr, qa)}
    res["baseline_phalp_fit"] = {"params": list(OLD), "odd": err(te, OLD), "even": err(tr, OLD)}
    qf = fit(P, False)
    res["final_A_all_pairs"] = {"camera_height_m": float(qf[0]), "pitch_down_rad": float(qf[1]), "yaw_rad": float(qf[2]), "all": err(P, qf)}
    # constant-vs-range bias after the fit
    x, y = backproject(tuple(qf), P[:, 1], P[:, 2])
    rr, rl = np.hypot(x, y), np.hypot(P[:, 3], P[:, 4])
    res["final_A_bias_by_lidar_range"] = {f"{lo}-{hi} m": float(np.median((rr - rl)[(rl >= lo) & (rl < hi)])) for lo, hi in ((2, 5), (5, 8), (8, 11), (11, 15))}
    (ROOT / "scand-hst/reports/camera_calibration_lidar.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
