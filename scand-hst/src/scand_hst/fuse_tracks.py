"""Camera + LiDAR FUSED person trajectory: one past-only constant-velocity Kalman filter per linked identity that takes BOTH measurements.
Identity link: a camera track (v1_bulk/rec<N>/camera_people.parquet) and an old LiDAR track (match_core.tracks(rec, "lidar")) that v1_match / the survey box rule decided are the same person.
State [x, y, vx, vy] in the odom frame; acceleration noise q = 1 (m/s^2) (as unify_lidar, fixed in advance, not tuned); LiDAR measurement = detection centre, sigma_L = 0.3 m (unify_lidar); camera measurement =
foot point back-projected with the lidar-fitted extrinsics (robot frame at the camera frame time, moved to odom with the robot pose at that time), sigma_C = 0.8 m (the camera and LiDAR positions of the same
person differ by 0.65 m median, 2.1 m at the 90th percentile in the Stage 2C store, so 0.8 m is a data-driven choice, not tuned on any label). Each measurement is gated at the 99% chi-square level (2 dof) and skipped when it fails.
Causal read-out: the value at a query time is the state of the last update at or before that time, predicted forward to it; if the last update is older than COAST s the value is NaN. Nothing uses a later measurement.
Usage: fused(rec, camera_track, lidar_track, t_query_ns) -> (xy [n,2] odom frame, n_cam_updates, n_lidar_updates)."""
from functools import lru_cache
import numpy as np, pandas as pd
from . import match_core as mc
from .calib_k import backproject

Q, SIG_L, SIG_C, GATE, COAST = 1.0, 0.3, 0.8, 9.21, 0.5


@lru_cache(maxsize=6)
def _cam(rec): return pd.read_parquet(mc.BULK / f"rec{rec}/camera_people.parquet")


@lru_cache(maxsize=6)
def _lid(rec): return mc.tracks(rec, "lidar")


def camera_xy_odom(rec, track):
    """Camera track -> (t_ns [n], xy_odom [n,2]); rows with a cut-off box bottom or no ground point are dropped."""
    c = _cam(rec); c = c[(c.track == int(track)) & ~c.truncated_bottom].sort_values("t_ns")
    if len(c) == 0: return np.zeros(0, np.int64), np.zeros((0, 2))
    cx, cy = (np.array(a).ravel() for a in backproject(mc._lidar_cal(), c.foot_u.values, c.foot_v.values)); t = c.t_ns.values.astype(np.int64)
    x, y, a = mc.pose_at(rec, t.astype(float)); xo = x + np.cos(a) * cx - np.sin(a) * cy; yo = y + np.sin(a) * cx + np.cos(a) * cy; ok = np.isfinite(xo) & np.isfinite(yo)
    return t[ok], np.stack([xo[ok], yo[ok]], 1)


def fused(rec, camera_track, lidar_track, tq):
    tl, xl = _lid(rec).get(int(lidar_track), (np.zeros(0, np.int64), np.zeros((0, 2)))); tc, xc = camera_xy_odom(rec, camera_track) if camera_track is not None and np.isfinite(camera_track) else (np.zeros(0, np.int64), np.zeros((0, 2)))
    ev = sorted([(int(t), 0, xl[i]) for i, t in enumerate(tl)] + [(int(t), 1, xc[i]) for i, t in enumerate(tc)], key=lambda e: (e[0], e[1]))
    return _filter(ev, tq, SIG_L)


def _filter(ev, tq, sig_l):
    out = np.full((len(tq), 2), np.nan); n = [0, 0]
    if not ev: return out, 0, 0
    tq = np.asarray(tq, np.int64); order = np.argsort(tq); x = None; P = None; t_last = None; qi = 0
    def predict(x, P, dt):
        F = np.eye(4); F[0, 2] = F[1, 3] = dt; G = np.array([[dt ** 2 / 2, 0], [0, dt ** 2 / 2], [dt, 0], [0, dt]]); return F @ x, F @ P @ F.T + Q * G @ G.T
    snaps = []   # (t, x, P) after each accepted update
    for t, kind, z in ev:
        if x is None:
            sg = sig_l if kind == 0 else SIG_C; x = np.array([z[0], z[1], 0.0, 0.0]); P = np.diag([sg ** 2, sg ** 2, 4.0, 4.0]); t_last = t; snaps.append((t, x.copy(), P.copy())); n[kind] += 1; continue
        dt = (t - t_last) / 1e9
        if dt < 0: continue
        xp, Pp = predict(x, P, dt) if dt > 0 else (x, P); sg = sig_l if kind == 0 else SIG_C; R = np.eye(2) * sg ** 2; H = np.zeros((2, 4)); H[0, 0] = H[1, 1] = 1
        S = H @ Pp @ H.T + R; v = z - H @ xp
        if v @ np.linalg.solve(S, v) > GATE: x, P, t_last = xp, Pp, t; continue   # gated out: coast, keep the prediction
        K = Pp @ H.T @ np.linalg.inv(S); x = xp + K @ v; P = (np.eye(4) - K @ H) @ Pp; t_last = t; snaps.append((t, x.copy(), P.copy())); n[kind] += 1
    st = np.array([s[0] for s in snaps], np.int64)
    for k in order:
        j = np.searchsorted(st, tq[k], side="right") - 1
        if j < 0: continue
        dt = (tq[k] - st[j]) / 1e9
        if dt > COAST: continue
        out[k] = (predict(snaps[j][1], snaps[j][2], dt)[0] if dt > 0 else snaps[j][1])[:2]
    return out, n[1], n[0]


SIG_CONE = 0.4   # cone cluster centroid (LiDAR points inside the camera box's viewing cone): slightly noisier than a detector centre because a partly seen person biases the centroid


def fused_cone(rec, camera_track, cone_t, cone_xy_robot, tq):
    """Same filter as fused(), but the LiDAR evidence is the cone pairing (cone_pair.py): cluster centroids given in the robot frame at their scan times (cone_t, ns). Camera evidence as before."""
    x, y, a = mc.pose_at(rec, np.asarray(cone_t, float)); xo = x + np.cos(a) * cone_xy_robot[:, 0] - np.sin(a) * cone_xy_robot[:, 1]; yo = y + np.sin(a) * cone_xy_robot[:, 0] + np.cos(a) * cone_xy_robot[:, 1]
    tc, xc = camera_xy_odom(rec, camera_track) if camera_track is not None and np.isfinite(camera_track) else (np.zeros(0, np.int64), np.zeros((0, 2)))
    ev = sorted([(int(t), 0, np.array([xo[i], yo[i]])) for i, t in enumerate(cone_t)] + [(int(t), 1, xc[i]) for i, t in enumerate(tc)], key=lambda e: (e[0], e[1]))
    return _filter(ev, tq, SIG_CONE)
