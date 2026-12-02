"""Step M3: score a released person trajectory against SCAND camera or lidar tracks (odom frame).

A released trajectory is a list of (time, x, y) with x forward / y left in the robot frame at that row's time (SNS) or at the
episode's first row (STARS; moved to odom by `stars_to_odom`). Tracks are interpolated at the query times, never extrapolated
beyond `TOL_S`. Cost is the median Euclidean distance over the rows the track covers; shape residual (offset removed) is kept
as a second number because camera ranges carry a constant bias. Nothing here accepts a match; decisions use thresholds frozen on
SNS (see `validate_sns`).
"""

import json
import os
from functools import lru_cache

from scipy.optimize import linear_sum_assignment
from pathlib import Path

import numpy as np
import pandas as pd

BULK = Path(__file__).resolve().parents[3] / "datasets/scand_stars_aligned/v1_bulk"
CAL = os.environ.get("SCAND_CAL", "phalp")  # camera ground-plane model: phalp (calib_k) | lidar (calib_lidar, final_A)
TOL_S = 0.25
MIN_ROWS = 5


@lru_cache(maxsize=8)
def odom(rec):
    z = np.load(BULK / f"rec{rec}/odom.npz")["odom"]
    return z[:, 0], z[:, 1], z[:, 2], np.unwrap(z[:, 3])


def pose_at(rec, t_ns):
    t, x, y, a = odom(rec)
    return np.interp(t_ns, t, x), np.interp(t_ns, t, y), np.interp(t_ns, t, a)


def robot_to_odom(rec, t_ns, xy):
    """Positions in the robot frame at each row's own time -> odom frame."""
    x0, y0, a0 = pose_at(rec, np.asarray(t_ns, float))
    c, s = np.cos(a0), np.sin(a0)
    return np.stack([x0 + c * xy[:, 0] - s * xy[:, 1], y0 + s * xy[:, 0] + c * xy[:, 1]], 1)


def stars_to_odom(rec, start_odom_idx, xy):
    """Positions in the robot frame at the episode's first row -> odom frame."""
    t, x, y, a = odom(rec)
    c, s = np.cos(a[start_odom_idx]), np.sin(a[start_odom_idx])
    return np.stack([x[start_odom_idx] + c * xy[:, 0] - s * xy[:, 1], y[start_odom_idx] + s * xy[:, 0] + c * xy[:, 1]], 1)


def _lidar_cal():
    q = json.loads((BULK.parents[2] / "scand-hst/reports/camera_calibration_lidar.json").read_text())["final_A_all_pairs"]
    return q["camera_height_m"], q["pitch_down_rad"], q["yaw_rad"]


def tracks(rec, kind):
    return _tracks(rec, kind, CAL)


@lru_cache(maxsize=8)
def _tracks(rec, kind, cal):
    """dict track id -> (t_ns array, xy array in odom). kind: camera | lidar. Camera positions use the `cal` ground-plane model."""
    d = BULK / f"rec{rec}"
    if kind == "camera":
        df = pd.read_parquet(d / "camera_people.parquet")
        df = df[df.position_valid].rename(columns={"track": "trk"})
        if cal == "lidar" and len(df):
            from .calib_k import backproject

            x, y = backproject(_lidar_cal(), df.foot_u.values, df.foot_v.values)
            px_, py_, pa = pose_at(rec, df.t_ns.values.astype(float))
            df = df.assign(ox=px_ + np.cos(pa) * x - np.sin(pa) * y, oy=py_ + np.sin(pa) * x + np.cos(pa) * y)
            df = df[np.hypot(x, y) < 25]
    else:
        df = pd.read_parquet(d / "lidar_tracks.parquet")
    out = {}
    for k, g in df.sort_values("t_ns").groupby("trk"):
        out[int(k)] = (g.t_ns.values, g[["ox", "oy"]].values)
    return out


def score(rec, kind, tq, pq, min_cov=0.5):
    """tq: (n,) ns, pq: (n,2) odom. Returns a DataFrame of candidate tracks sorted by median distance."""
    tq, pq = np.asarray(tq, np.int64), np.asarray(pq, float)
    lo, hi = tq.min() - TOL_S * 1e9, tq.max() + TOL_S * 1e9
    need = max(MIN_ROWS, int(np.ceil(min_cov * len(tq))))
    rows = []
    for k, (t, xy) in tracks(rec, kind).items():
        if t[-1] < lo or t[0] > hi:
            continue
        j = np.searchsorted(t, tq)
        near = np.minimum(np.abs(t[np.clip(j, 0, len(t) - 1)] - tq), np.abs(t[np.clip(j - 1, 0, len(t) - 1)] - tq))
        ok = near <= TOL_S * 1e9
        if ok.sum() < need:
            continue
        ix = np.interp(tq, t, xy[:, 0]), np.interp(tq, t, xy[:, 1])
        d = np.hypot(ix[0] - pq[:, 0], ix[1] - pq[:, 1])[ok]
        off = np.array([(ix[0] - pq[:, 0])[ok].mean(), (ix[1] - pq[:, 1])[ok].mean()])
        shape = np.hypot(ix[0][ok] - pq[ok, 0] - off[0], ix[1][ok] - pq[ok, 1] - off[1])
        rx, ry, _ = pose_at(rec, tq.astype(float))
        rq, rt = np.hypot(pq[:, 0] - rx, pq[:, 1] - ry), np.hypot(ix[0] - rx, ix[1] - ry)
        db = np.arctan2(ix[1] - ry, ix[0] - rx) - np.arctan2(pq[:, 1] - ry, pq[:, 0] - rx)
        db = np.abs((db + np.pi) % (2 * np.pi) - np.pi)
        lat = (rq * db)[ok]
        dr = (rt - rq)[ok]
        both = ok[1:] & ok[:-1]
        dt = np.maximum(np.diff(tq) / 1e9, 1e-3)
        vq = np.diff(pq, axis=0) / dt[:, None]
        vt = np.stack([np.diff(ix[0]), np.diff(ix[1])], 1) / dt[:, None]
        vel_err = float(np.median(np.hypot(*(vt - vq)[both].T))) if both.any() else float("nan")
        rows.append({"track": k, "n_rows": int(ok.sum()), "lat_med": float(np.median(lat)), "bearing_deg": float(np.degrees(np.median(db[ok]))),
                     "range_bias": float(np.median(dr)), "range_mad": float(np.median(np.abs(dr - np.median(dr)))), "vel_err": vel_err,
                     "median_d": float(np.median(d)), "p90_d": float(np.percentile(d, 90)),
                     "shape_rms": float(np.sqrt((shape ** 2).mean())), "offset_x": float(off[0]), "offset_y": float(off[1])})
    return pd.DataFrame(rows).sort_values("median_d").reset_index(drop=True) if rows else pd.DataFrame(
        columns=["track", "n_rows", "lat_med", "bearing_deg", "range_bias", "range_mad", "vel_err", "median_d", "p90_d", "shape_rms", "offset_x", "offset_y"])


def margin(df, col="median_d"):
    """Second-best value of `col` minus best (inf when there is only one candidate)."""
    if len(df) == 0:
        return np.nan
    v = np.sort(df[col].values)
    return float(v[1] - v[0]) if len(v) > 1 else float("inf")


def assign(cands, cost_cap=4.0, col="median_d"):
    """Joint one-to-one assignment of persons to tracks (Hungarian). cands: person id -> score() frame.
    A pair costlier than `cost_cap` is left unassigned. Returns person id -> track id or None."""
    pids = list(cands)
    trks = sorted({int(t) for c in cands.values() for t in c.track})
    out = {p: None for p in pids}
    if not pids or not trks:
        return out
    C = np.full((len(pids), len(trks)), 1e3)
    for i, p in enumerate(pids):
        for r in cands[p].itertuples():
            C[i, trks.index(int(r.track))] = getattr(r, col)
    for i, j in zip(*linear_sum_assignment(C)):
        if C[i, j] <= cost_cap:
            out[pids[i]] = trks[j]
    return out


def bearing_agree(rec, kind_a, trk_a, kind_b, trk_b, tq, max_deg=4.0, tol_s=0.2):
    """Fraction of query times where two tracks (possibly of different sensors) lie within `max_deg` of bearing from the robot."""
    ta, xa = tracks(rec, kind_a)[trk_a]
    tb, xb = tracks(rec, kind_b)[trk_b]
    hits = []
    for t in np.asarray(tq, np.int64):
        if np.abs(ta - t).min() > tol_s * 1e9 or np.abs(tb - t).min() > tol_s * 1e9:
            continue
        rx, ry, _ = pose_at(rec, float(t))
        ba = np.arctan2(np.interp(t, ta, xa[:, 1]) - ry, np.interp(t, ta, xa[:, 0]) - rx)
        bb = np.arctan2(np.interp(t, tb, xb[:, 1]) - ry, np.interp(t, tb, xb[:, 0]) - rx)
        hits.append(abs((ba - bb + np.pi) % (2 * np.pi) - np.pi) < np.deg2rad(max_deg))
    return (float(np.mean(hits)), len(hits)) if hits else (None, 0)


# ---------------------------------------------------------------- image-space matching (works for cut-off boxes)
def _phalp_cal():
    q = json.loads((BULK.parents[2] / "scand-hst/reports/camera_calibration_known_K.json").read_text())["params"]
    return q["camera_height_m"], q["pitch_down_rad"], q["yaw_rad"]


@lru_cache(maxsize=8)
def img_tracks(rec):
    """dict track id -> (t_ns, box centre u, box width, robot-frame bearing of the ray through the centre). All camera rows."""
    from .calib_k import K, backproject

    df = pd.read_parquet(BULK / f"rec{rec}/camera_people.parquet")
    if "t_ns" not in df:
        return {}
    uc = (df.x0.values + df.x1.values) / 2
    x, y = backproject(_phalp_cal(), uc, np.full(len(df), K["cy"] + 150.0))
    df = df.assign(uc=uc, w=df.x1 - df.x0, bear=np.arctan2(y, x))
    return {int(k): (g.t_ns.values, g.uc.values, g.w.values, g.bear.values) for k, g in df.sort_values("t_ns").groupby("track")}


def _robot_frame(rec, tq, pq):
    x0, y0, a0 = pose_at(rec, np.asarray(tq, float))
    dx, dy = pq[:, 0] - x0, pq[:, 1] - y0
    return np.cos(a0) * dx + np.sin(a0) * dy, -np.sin(a0) * dx + np.cos(a0) * dy


def score_image(rec, tq, pq, min_cov=0.5, dt_max=0.07):
    """Candidate camera tracks by where the released position falls horizontally in each box (box width units)."""
    from .calib_k import project

    tq = np.asarray(tq, np.int64)
    xr, yr = _robot_frame(rec, tq, pq)
    ok_pred = xr > 0.5
    u_pred = np.full(len(tq), np.nan)
    u_pred[ok_pred] = project(_phalp_cal(), xr[ok_pred], yr[ok_pred])[0]
    u_pred[(u_pred < -100) | (u_pred > 1380)] = np.nan
    need = max(MIN_ROWS, int(np.ceil(min_cov * np.isfinite(u_pred).sum())))
    rows = []
    for k, (t, uc, w, bear) in img_tracks(rec).items():
        if t[-1] < tq.min() - 1e8 or t[0] > tq.max() + 1e8:
            continue
        j = np.clip(np.searchsorted(t, tq), 1, max(len(t) - 1, 1)) if len(t) > 1 else np.zeros(len(tq), int)
        j = np.where(np.abs(t[np.clip(j - 1, 0, len(t) - 1)] - tq) < np.abs(t[np.clip(j, 0, len(t) - 1)] - tq), j - 1, j)
        j = np.clip(j, 0, len(t) - 1)
        ok = (np.abs(t[j] - tq) <= dt_max * 1e9) & np.isfinite(u_pred)
        if ok.sum() < max(need, MIN_ROWS):
            continue
        du = np.abs(uc[j] - u_pred)[ok] / np.maximum(w[j][ok], 60.0)
        rows.append({"track": k, "n_rows": int(ok.sum()), "img_cost": float(np.median(du)), "img_p90": float(np.percentile(du, 90))})
    cols = ["track", "n_rows", "img_cost", "img_p90"]
    return pd.DataFrame(rows, columns=cols).sort_values("img_cost").reset_index(drop=True)


def bearing_agree_img(rec, cam_trk, lid_trk, tq, max_deg=4.0, tol_s=0.2):
    """Camera ray bearing (from the box centre) vs lidar track bearing, both in the robot frame at each row time."""
    tc, _, _, bc = img_tracks(rec)[cam_trk]
    tl, xl = tracks(rec, "lidar")[lid_trk]
    hits = []
    for t in np.asarray(tq, np.int64):
        jc = int(np.argmin(np.abs(tc - t)))
        if abs(tc[jc] - t) > 0.07e9 or np.abs(tl - t).min() > tol_s * 1e9:
            continue
        x, y = _robot_frame(rec, np.array([t]), np.array([[np.interp(t, tl, xl[:, 0]), np.interp(t, tl, xl[:, 1])]]))
        d = np.arctan2(y[0], x[0]) - bc[jc]
        hits.append(abs((d + np.pi) % (2 * np.pi) - np.pi) < np.deg2rad(max_deg))
    return (float(np.mean(hits)), len(hits)) if hits else (None, 0)
