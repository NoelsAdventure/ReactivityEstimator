"""Stage 1.2: ESTIMATED ground-plane model of the SCAND front camera (`/image_raw/compressed`).

The bags record no intrinsics or extrinsics for this camera (frame 'camera', no camera_info, no TF to
body/base_link), so the model is fitted to SNS (robot-frame person position, bbox) pairs:
    u = cx - f * y / x          (bbox horizontal centre)
    v = cy + f * h / x          (bbox bottom, person standing on the ground plane)
x forward, y left (robot frame). This is a pinhole/ground-plane approximation (pitch absorbed in cy,
no lens distortion), good for a coarse association prior only. Residuals are reported leave-one-
recording-out so generalisation to unseen recordings is measured, not assumed.

Usage: python -m scand_hst.calib fit   # writes reports/camera_calibration.json
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

WS = Path(__file__).resolve().parents[3]
SNS = WS / "datasets" / "socialnav_sub" / "data"
OUT = WS / "scand-hst" / "reports" / "camera_calibration.json"
X_RANGE = (2.0, 20.0)
IMG_W, IMG_H = 1280, 720


def load_pairs():
    rows = []
    for f in glob.glob(str(SNS / "prompts" / "*" / "*_localized_obj_coords.json")):
        j = json.loads(Path(f).read_text())
        rec = int(Path(f).parent.name.split("_")[0])
        for tr in j["track_id_to_object_trajectory"].values():
            for s in tr:
                x0, y0, x1, y1 = s["bbox"]
                rows.append((rec, float(s["center_x"]), float(s["center_y"]), (x0 + x1) / 2, y1, y1 - y0))
    a = np.array(rows)
    return a[(a[:, 1] > X_RANGE[0]) & (a[:, 1] < X_RANGE[1])]


def project(p, x, y):
    f, h, cx, cy = p
    return cx - f * y / x, cy + f * h / x


def fit(a):
    x, y, u, v = a[:, 1], a[:, 2], a[:, 3], a[:, 4]

    def res(p):
        pu, pv = project(p, x, y)
        return np.r_[pu - u, pv - v]

    r = least_squares(res, [750, 1.0, 640, 360], loss="soft_l1", f_scale=20)
    return r.x


def errors(p, a):
    pu, pv = project(p, a[:, 1], a[:, 2])
    return np.abs(pu - a[:, 3]), np.abs(pv - a[:, 4])


def summarize(e):
    return {"median": float(np.median(e)), "p90": float(np.percentile(e, 90))}


def run():
    a = load_pairs()
    p = fit(a)
    eu, ev = errors(p, a)
    loro = {}
    all_u, all_v = [], []
    for rec in sorted(set(a[:, 0].astype(int))):
        te, tr = a[a[:, 0] == rec], a[a[:, 0] != rec]
        if len(te) < 20:
            continue
        pr = fit(tr)
        u_, v_ = errors(pr, te)
        loro[int(rec)] = {"n": int(len(te)), "u_med_px": float(np.median(u_)), "v_med_px": float(np.median(v_))}
        all_u.append(u_)
        all_v.append(v_)
    res = {
        "status": "ESTIMATED from SNS pairs; no recorded camera intrinsics/extrinsics for /image_raw",
        "params": {"f": float(p[0]), "camera_height_m": float(p[1]), "cx": float(p[2]), "cy": float(p[3])},
        "x_range_m": X_RANGE,
        "n_pairs": int(len(a)),
        "in_sample": {"u": summarize(eu), "v": summarize(ev)},
        "leave_one_recording_out": {"u": summarize(np.concatenate(all_u)), "v": summarize(np.concatenate(all_v)),
                                    "per_recording": loro},
        "recorded_in_bag": {
            "tf_edges": ["base_link->velodyne", "body->flat_body", "body->vision", "odom->gpe", "odom->body"],
            "front_camera": "no camera_info, no TF",
            "spot_fisheyes": "camera_info present (K, zero D), grayscale 640x480, no TF extrinsics",
        },
    }
    OUT.write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["fit"])
    ap.parse_args()
    r = run()
    print(json.dumps({k: r[k] for k in ("params", "in_sample")}, indent=1))
    print("LORO", json.dumps({k: v for k, v in r["leave_one_recording_out"].items() if k != "per_recording"}))
