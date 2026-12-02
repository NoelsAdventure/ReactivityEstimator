"""Ground-plane camera model for the SCAND Spot front camera with the PROVIDED intrinsics.

Intrinsics (given by the user from the SCAND Spot camera config, `scand_spot`): fx 623.3087, fy 624.91863, cx 640, cy 360,
1280x720; no distortion model supplied (assumed zero, unverified). Extrinsics are still not recorded in the bags, so
camera height h, pitch (down +) and yaw are FITTED to SocialNav-SUB (robot-frame position, bbox) pairs. Those positions
come from PHALP, so this is a consistency fit to a tracker, not independent ground truth. Foot point = bbox bottom centre.

    camera axes: right r=(0,-1,0), forward f=(cos p,0,-sin p), down d=(-sin p,0,-cos p) in the robot frame (x fwd, y left, z up)
Usage: python -m scand_hst.calib_k fit
"""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .calib import load_pairs

WS = Path(__file__).resolve().parents[3]
OUT = WS / "scand-hst" / "reports" / "camera_calibration_known_K.json"
K = dict(fx=623.3087, fy=624.91863, cx=640.0, cy=360.0)


def project(p, x, y):
    h, pitch, yaw = p
    c, s = np.cos(yaw), np.sin(yaw)
    xr, yr = c * x + s * y, -s * x + c * y
    Xc = -yr
    Yc = -xr * np.sin(pitch) + h * np.cos(pitch)
    Zc = xr * np.cos(pitch) + h * np.sin(pitch)
    return K["cx"] + K["fx"] * Xc / Zc, K["cy"] + K["fy"] * Yc / Zc


def backproject(p, u, v):
    """Pixel on the ground plane -> robot-frame (x, y); NaN above the horizon."""
    h, pitch, yaw = p
    a, b = (np.asarray(u) - K["cx"]) / K["fx"], (np.asarray(v) - K["cy"]) / K["fy"]
    dx = a * 0 + np.cos(pitch) - b * np.sin(pitch)
    dy = -a
    dz = -np.sin(pitch) - b * np.cos(pitch)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(dz < -1e-6, -h / dz, np.nan)
    x, y = t * dx, t * dy
    c, s = np.cos(yaw), np.sin(yaw)  # undo the yaw used in project()
    return c * x - s * y, s * x + c * y


def fit(a):
    x, y, u, v = a[:, 1], a[:, 2], a[:, 3], a[:, 4]

    def res(p):
        pu, pv = project(p, x, y)
        return np.r_[pu - u, pv - v]

    return least_squares(res, [1.0, 0.0, 0.0], loss="soft_l1", f_scale=20).x


def errs(p, a):
    pu, pv = project(p, a[:, 1], a[:, 2])
    bx, by = backproject(p, a[:, 3], a[:, 4])
    return np.abs(pu - a[:, 3]), np.abs(pv - a[:, 4]), np.hypot(bx - a[:, 1], by - a[:, 2])


def summ(e):
    e = e[np.isfinite(e)]
    return {"median": float(np.median(e)), "p90": float(np.percentile(e, 90))}


def run():
    a = load_pairs()
    p = fit(a)
    eu, ev, ep = errs(p, a)
    L = [[], [], []]
    for rec in sorted(set(a[:, 0].astype(int))):
        te, tr = a[a[:, 0] == rec], a[a[:, 0] != rec]
        if len(te) < 20:
            continue
        for l, e in zip(L, errs(fit(tr), te)):
            l.append(e)
    res = {"status": "intrinsics PROVIDED (distortion unknown); height/pitch/yaw ESTIMATED from SNS PHALP pairs",
           "K": K, "params": {"camera_height_m": float(p[0]), "pitch_down_rad": float(p[1]), "yaw_rad": float(p[2])},
           "n_pairs": int(len(a)),
           "in_sample": {"u_px": summ(eu), "v_px": summ(ev), "position_m": summ(ep)},
           "leave_one_recording_out": {"u_px": summ(np.concatenate(L[0])), "v_px": summ(np.concatenate(L[1])),
                                       "position_m": summ(np.concatenate(L[2]))}}
    OUT.write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    print(json.dumps(run(), indent=1))
