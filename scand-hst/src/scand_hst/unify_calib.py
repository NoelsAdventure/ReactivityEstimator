"""Timing and calibration checks for the camera <-> LiDAR link (tuned on the tuning recordings only, reported on the evaluation recordings).
1) timing: re-run the association with the lidar state looked up at t - shift (shift in ms) and report the median |bearing residual| and the matched count; the estimated offset is the shift at the curve minimum
   (parabolic refinement). Bag record times are used for all sensors (header stamps differ from record times by +7.7 ms camera, +3.5 ms lidar, +2.7 ms odom on rec 67).
2) calibration: robust least squares of (height, pitch, yaw, forward offset, lateral offset) so that the lidar ground point of each confidently matched person projects onto the camera box foot point
   (non-truncated boxes). Residuals are reported as pixels, bearing (deg) and range (m) before and after; positions are never averaged. Usage: python -m scand_hst.unify_calib --tune 25 63 99 --eval 28 74 81 106"""
import argparse, json
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from . import unify_assoc as A
from .calib_k import K, backproject

SHIFTS = [-150, -100, -75, -50, -25, 0, 25, 50, 75, 100, 150]


def cache(rec):
    cam, ks, old = A.load(rec); return cam, ks


def timing_curve(recs, cal):
    out = {}
    for s in SHIFTS:
        res = []; n = 0
        for r in recs:
            cam, ks = cache(r); p = A.frame_candidates(r, cam, ks, cal, shift_ms=s); m = p[p.matched & (p.p_assoc >= 0.5)]; res.append(np.abs(m.dtheta_deg.values)); n += len(m)
        a = np.concatenate(res); out[s] = {"matched": int(n), "median_abs_dtheta_deg": float(np.median(a)), "mean_abs_dtheta_deg": float(a.mean())}
    xs = np.array(SHIFTS, float); ys = np.array([out[s]["median_abs_dtheta_deg"] for s in SHIFTS]); i = int(np.argmin(ys))
    if 0 < i < len(xs) - 1:
        c = np.polyfit(xs[i - 1:i + 2], ys[i - 1:i + 2], 2); best = float(-c[1] / (2 * c[0])) if c[0] > 0 else float(xs[i])
    else: best = float(xs[i])
    return out, best


def foot_resid(cal5, d):
    h, p, y, dx, dy = cal5; c, s = np.cos(y), np.sin(y)
    xr, yr = d.xr.values - dx, d.yr.values - dy; xr, yr = c * xr + s * yr, -s * xr + c * yr  # yaw about the camera: same convention as calib_k.project
    u, v, _ = A.project_pts((h, p, 0.0), xr, yr, 0.0); return np.concatenate([u - d.foot_u.values, v - d.foot_v.values])


def link_pairs(recs, cal, shift):
    out = []
    for r in recs:
        cam, ks = cache(r); p = A.frame_candidates(r, cam, ks, cal, shift_ms=shift); lk = A.link_tracks(p, cam); ok = lk[lk.status == "linked"]
        m = p[p.matched & (p.p_assoc >= 0.8) & ~p.trunc_bottom].merge(ok[["cam_track", "lidar_track"]], on=["cam_track", "lidar_track"]); out.append(m.assign(rec=r))
    return pd.concat(out, ignore_index=True)


def errors(d, cal5):
    """Residuals of the camera foot point against the lidar ground point, all in the robot frame (camera offset added back for the refit)."""
    h, p, y, dx, dy = cal5; c, s = np.cos(y), np.sin(y); xr, yr = d.xr.values - dx, d.yr.values - dy; xr, yr = c * xr + s * yr, -s * xr + c * yr
    u, v, _ = A.project_pts((h, p, 0.0), xr, yr, 0.0); bx, by = backproject((h, p, y), d.foot_u.values, d.foot_v.values); bx, by = bx + dx, by + dy
    ok = np.isfinite(bx) & np.isfinite(by); L = np.hypot(d.xr.values, d.yr.values)[ok]; C = np.hypot(bx[ok], by[ok]); dth = np.rad2deg(A.wrap(np.arctan2(by[ok], bx[ok]) - np.arctan2(d.yr.values[ok], d.xr.values[ok])))
    dpos = np.hypot(bx[ok] - d.xr.values[ok], by[ok] - d.yr.values[ok])
    return {"n": int(len(d)), "n_finite": int(ok.sum()), "median_abs_du_px": float(np.median(np.abs(u - d.foot_u))), "median_abs_dv_px": float(np.median(np.abs(v - d.foot_v))), "median_abs_bearing_deg": float(np.median(np.abs(dth))),
            "median_range_resid_m": float(np.median(C - L)), "median_abs_range_resid_m": float(np.median(np.abs(C - L))), "p90_abs_range_resid_m": float(np.percentile(np.abs(C - L), 90)),
            "median_position_gap_m": float(np.median(dpos)), "p90_position_gap_m": float(np.percentile(dpos, 90))}


def main(tune, evals):
    cal0 = A.calibration(); curve, best = timing_curve(tune, cal0); shift = float(np.clip(round(best / 5) * 5, -150, 150)); use = shift if abs(best) >= 20 else 0.0
    c5_0 = np.array([*cal0, 0.0, 0.0]); dtr = link_pairs(tune, cal0, use)
    fit = least_squares(foot_resid, c5_0, args=(dtr,), loss="soft_l1", f_scale=15.0, bounds=([0.6, -0.1, -0.1, -0.6, -0.6], [1.6, 0.15, 0.1, 0.9, 0.6]))
    res = {"timing": {"curve_tuning_recs": curve, "estimated_offset_ms": best, "used_offset_ms": use, "note": "offset applied only if |estimate| >= 20 ms"}, "start": {"height": cal0[0], "pitch": cal0[1], "yaw": cal0[2]},
           "refit": {"height": fit.x[0], "pitch": fit.x[1], "yaw": fit.x[2], "offset_fwd": fit.x[3], "offset_left": fit.x[4], "n_pairs_tuning": int(len(dtr))}, "residuals": {}}
    for name, recs in (("tuning", tune), ("evaluation", evals)):
        d = link_pairs(recs, cal0, use); res["residuals"][name] = {"start_calibration": errors(d, c5_0), "refit_calibration": errors(d, fit.x)}
    (A.REP / "unify_calibration.json").write_text(json.dumps(res, indent=1)); print(json.dumps({k: v for k, v in res.items() if k != "timing"}, indent=1)); print("timing curve (median |dtheta| deg):", {s: round(v["median_abs_dtheta_deg"], 3) for s, v in curve.items()}, "estimate", round(best, 1), "ms")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tune", type=int, nargs="+", required=True); ap.add_argument("--eval", type=int, nargs="+", required=True); a = ap.parse_args(); main(a.tune, a.eval)
