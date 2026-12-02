"""Camera <-> LiDAR person association on the cached observations (YOLO12m+ByteTrack boxes, VoxelNeXt detections tracked by unify_lidar).
Two methods, both producing a link table and a shared person_uid (connected components of accepted links; unmatched tracks keep their own uid):
  baseline  : the existing rule generalised to every track pair: share of camera frames whose box-centre bearing is within 4 deg of the (old, nearest-neighbour) lidar track's bearing; one-to-one.
  jrmot_lite: JRMOT-INSPIRED, not a reproduction. Per camera frame: predicted lidar state (causal: latest scan <= frame time, extrapolated with the Kalman velocity), geometric gating on bearing (sigma from box width, calibration, lidar
              uncertainty), projected-box (horizontal) overlap, weak range consistency, joint Hungarian assignment with a dummy 'no match' cost, soft association probabilities (JPDA-LITE: independent per-frame softmax with a dummy
              hypothesis, NOT joint JPDA marginals). Evidence accumulates over frames per (camera track, lidar track); a pair is linked only with enough support, a margin over the runner-up and no temporal conflict;
              otherwise it is marked ambiguous. Camera ground-plane positions are never averaged with lidar positions; lidar is the metric reference.
Calibration starting point: camera_calibration_lidar.json `final_A_all_pairs` (height, pitch, yaw; provided intrinsics). All times are bag record times (header-stamp offsets: camera +7.7 ms, lidar +3.5 ms, odom +2.7 ms, measured on rec 67)."""
import json
from functools import lru_cache
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
from .calib_k import K, backproject
from . import match_core as mc

WS = Path(__file__).resolve().parents[3]; BULK = mc.BULK; UNI = WS / "datasets/scand_stars_aligned/v1_unified"; REP = WS / "scand-hst/reports"
MAX_DTHETA_DEG = 1.5  # link kept only if the mean |bearing residual| of its matched frames is below this (chosen on tuning recordings 25, 63, 99 against placebo links; reports/unify_link_threshold.json)
FOV_DEG, MIN_MATCH, MIN_FRAC, MARGIN, AGREE_DEG, SIG_CAL, SIG_U, PERSON_W = 38.0, 5, 0.5, 0.2, 4.0, np.deg2rad(1.5), 0.15, 0.6
DUMMY = 0.5 * 3.0 ** 2  # cost of leaving a camera box (or lidar state) unmatched = a 3-sigma bearing residual
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


def calibration(path=None):
    q = json.loads((REP / "camera_calibration_lidar.json").read_text())["final_A_all_pairs"] if path is None else json.loads(Path(path).read_text())
    return (q["camera_height_m"], q["pitch_down_rad"], q["yaw_rad"])


def calibration_refit():
    """(height, pitch, yaw, forward offset, left offset) fitted on the tuning recordings only (unify_calib.py)."""
    q = json.loads((REP / "unify_calibration.json").read_text())["refit"]; return (q["height"], q["pitch"], q["yaw"], q["offset_fwd"], q["offset_left"])


def project_pts(cal, xr, yr, z):
    """Robot-frame points (x fwd, y left, z up, ground at z=0) -> pixels; Zc is the optical-axis depth."""
    h, p, _ = cal; Xc = -yr; Yc = -xr * np.sin(p) + (h - z) * np.cos(p); Zc = xr * np.cos(p) + (h - z) * np.sin(p)
    return K["cx"] + K["fx"] * Xc / Zc, K["cy"] + K["fy"] * Yc / Zc, Zc


def to_robot(rec, t_ns, x_odom, y_odom):
    x0, y0, a0 = mc.pose_at(rec, float(t_ns)); dx, dy = x_odom - x0, y_odom - y0
    return np.cos(a0) * dx + np.sin(a0) * dy, -np.sin(a0) * dx + np.cos(a0) * dy


def load(rec):
    cam = pd.read_parquet(BULK / f"rec{rec}/camera_people.parquet").reset_index(names="cam_row")
    ks = pd.read_parquet(UNI / f"rec{rec}/lidar_kf_states.parquet"); ks = ks[ks.confirmed_final].reset_index(drop=True)
    old = pd.read_parquet(BULK / f"rec{rec}/lidar_tracks.parquet")
    return cam, ks, old


def frame_candidates(rec, cam, ks, cal, max_age_ms=250, shift_ms=0.0):
    """JRMOT-lite per-frame costs. Returns the pair table (one row per gated camera-box/lidar-state pair, with the Hungarian result) and the per-frame lidar-in-FOV count."""
    scan_t = ks.groupby("scan").t_ns.first(); st_t = scan_t.index.values; tt = scan_t.values; by_scan = {s: g for s, g in ks.groupby("scan")}; rows = []
    for fr, g in cam.groupby("frame"):
        t = int(g.t_ns.iloc[0]); te = t - int(shift_ms * 1e6); j = np.searchsorted(tt, te, side="right") - 1  # lidar state looked up at t - shift (causal for shift >= 0)
        if j < 0 or te - tt[j] > max_age_ms * 1e6: continue
        s = by_scan[st_t[j]]; dt = (te - s.t_ns.values) / 1e9; xo, yo = s.x_odom.values + s.vx.values * dt, s.y_odom.values + s.vy.values * dt
        xr, yr = to_robot(rec, t, xo, yo); dx, dy = (cal[3], cal[4]) if len(cal) == 5 else (0.0, 0.0); cal3 = tuple(cal[:3])
        xc, yc = xr - dx, yr - dy; r = np.hypot(xc, yc); bl = np.arctan2(yc, xc)  # lidar point as seen from the camera position
        ub, _, _ = project_pts(cal3, xc, yc, 0.0); fov = (xc > 0.5) & (np.abs(np.rad2deg(bl)) < FOV_DEG)
        if not fov.any(): continue
        ix = np.where(fov)[0]; uc = (g.x0.values + g.x1.values) / 2; w = np.maximum(g.x1.values - g.x0.values, 20.0)
        cx_, cy_ = backproject(cal3, uc, np.full(len(uc), K["cy"] + 150.0)); bc = np.arctan2(cy_, cx_)
        sp = np.sqrt(s.sigma_pos.values[ix] ** 2 + 0.3 ** 2 + (0.5 * dt[ix]) ** 2)
        dth = wrap(bc[:, None] - bl[ix][None]); sth = np.sqrt(SIG_CAL ** 2 + (SIG_U * w[:, None] / K["fx"]) ** 2 + (sp[None] / r[ix][None]) ** 2)
        wpx = PERSON_W * K["fx"] / np.maximum(r[ix], 0.5); lo, hi = ub[ix] - wpx / 2, ub[ix] + wpx / 2
        inter = np.maximum(0, np.minimum(g.x1.values[:, None], hi[None]) - np.maximum(g.x0.values[:, None], lo[None])); union = (g.x1.values - g.x0.values)[:, None] + wpx[None] - inter
        hiou = inter / np.maximum(union, 1e-6)
        fx_, fy_ = backproject(cal3, g.foot_u.values, g.foot_v.values); rc = np.hypot(fx_, fy_); okr = (~g.truncated_bottom.values) & np.isfinite(rc)
        dr = np.where(okr[:, None], rc[:, None] - r[ix][None], 0.0); sr = 0.7 + 0.12 * r[ix]
        cost = 0.5 * (dth / sth) ** 2 + 1.0 * (1 - hiou) + 0.25 * np.where(okr[:, None], (dr / sr[None]) ** 2, 0.0)
        gate = (np.abs(dth) <= 3 * sth) & ~(okr[:, None] & (np.abs(dr) > 4 * sr[None]))
        C = np.where(gate, cost, 1e6); cap = 2 * DUMMY
        ri, ci = linear_sum_assignment(np.where(C <= cap, C, 1e6)); m = {(a, b) for a, b in zip(ri, ci) if C[a, b] <= cap}
        e = np.where(gate, np.exp(-cost), 0.0); den = np.exp(-DUMMY) + e.sum(1, keepdims=True)
        for a in range(len(g)):
            for b in np.where(gate[a])[0]:
                rows.append((fr, int(g.cam_row.iloc[a]), int(g.track.iloc[a]), int(s.kf_track.values[ix[b]]), float(cost[a, b]), float(np.rad2deg(dth[a, b])), float(hiou[a, b]), float(dr[a, b]), float(e[a, b] / den[a, 0]), (a, b) in m, t, float(xr[ix[b]]), float(yr[ix[b]]), float(g.foot_u.iloc[a]), float(g.foot_v.iloc[a]), bool(g.truncated_bottom.iloc[a])))
    return pd.DataFrame(rows, columns=["frame", "cam_row", "cam_track", "lidar_track", "cost", "dtheta_deg", "hiou", "dr_m", "p_assoc", "matched", "t_ns", "xr", "yr", "foot_u", "foot_v", "trunc_bottom"])


def link_tracks(pairs, cam, min_match=MIN_MATCH, min_frac=MIN_FRAC, margin=MARGIN, max_dtheta=MAX_DTHETA_DEG):
    """Track-level decision from the accumulated frame evidence; allows 'ambiguous'. Returns the link table."""
    if not len(pairs): return pd.DataFrame(columns=["cam_track", "lidar_track", "n_match", "n_frames_cand", "match_frac", "mean_p", "mean_abs_dtheta_deg", "second_frac", "t0", "t1", "status"])
    nf = pairs.groupby("cam_track").frame.nunique().rename("n_frames_cand")
    g = pairs[pairs.matched].groupby(["cam_track", "lidar_track"]).agg(n_match=("frame", "size"), mean_p=("p_assoc", "mean"), mean_abs_dtheta_deg=("dtheta_deg", lambda x: float(np.abs(x).mean())), t0=("t_ns", "min"), t1=("t_ns", "max")).reset_index()
    g = g.merge(nf, on="cam_track"); g["match_frac"] = g.n_match / g.n_frames_cand; g["second_frac"] = 0.0; g["status"] = "ambiguous"
    for c, grp in g.groupby("cam_track"):
        grp = grp.sort_values("match_frac", ascending=False)
        for k, (i, r) in enumerate(grp.iterrows()):  # competing pairs are those overlapping in time with a better one
            comp = [x for _, x in grp.iloc[:k].iterrows() if x.t0 < r.t1 and r.t0 < x.t1]
            g.loc[i, "second_frac"] = comp[0].match_frac if comp else 0.0
            if r.n_match >= min_match and r.match_frac >= min_frac and r.mean_abs_dtheta_deg <= max_dtheta and (not comp):
                rival = [x for _, x in grp.iloc[k + 1:].iterrows() if x.t0 < r.t1 and r.t0 < x.t1]
                g.loc[i, "status"] = "linked" if (not rival or r.match_frac - max(x.match_frac for x in rival) >= margin) else "ambiguous"
    # a lidar track cannot serve two camera tracks that overlap in time: keep the stronger, mark the other ambiguous
    lk = g[g.status == "linked"].sort_values("match_frac", ascending=False)
    for l, grp in lk.groupby("lidar_track"):
        kept = []
        for i, r in grp.iterrows():
            if any(r.t0 < g.loc[j, "t1"] and g.loc[j, "t0"] < r.t1 for j in kept): g.loc[i, "status"] = "ambiguous"
            else: kept.append(i)
    return g


def baseline_links(rec, cam, old, tol_s=0.2):
    """Existing rule, applied to all track pairs: bearing of the box-centre ray vs the old lidar tracks' bearing within 4 deg, agree >= 0.7 over >= 5 frames; one-to-one."""
    cal_p = mc._phalp_cal(); sc = old.sort_values("t_ns"); st = sc.t_ns.values; hits = {}; rows = {}
    for fr, g in cam.groupby("frame"):
        t = int(g.t_ns.iloc[0]); lo, hi = np.searchsorted(st, t - int(tol_s * 1e9)), np.searchsorted(st, t + int(tol_s * 1e9)); s = sc.iloc[lo:hi]
        if not len(s): continue
        s = s.loc[s.groupby("trk").t_ns.apply(lambda x: (x - t).abs().idxmin()).values]; xr, yr = to_robot(rec, t, s.ox.values, s.oy.values); bl = np.arctan2(yr, xr)
        uc = (g.x0.values + g.x1.values) / 2; x, y = backproject(cal_p, uc, np.full(len(uc), K["cy"] + 150.0)); bc = np.arctan2(y, x)
        d = np.abs(wrap(bc[:, None] - bl[None])); fov = (xr > 0.5) & (np.abs(np.rad2deg(bl)) < FOV_DEG)
        for a in range(len(g)):
            for b in np.where(fov)[0]:
                k = (int(g.track.iloc[a]), int(s.trk.values[b])); rows[k] = rows.get(k, 0) + 1; hits[k] = hits.get(k, 0) + int(d[a, b] < np.deg2rad(AGREE_DEG))
    L = pd.DataFrame([{"cam_track": k[0], "lidar_track": k[1], "n_rows": n, "n_match": hits[k], "agree": hits[k] / n} for k, n in rows.items()])
    if not len(L): return L.assign(status=[])
    L = L[L.n_rows >= MIN_MATCH].copy(); L["status"] = "ambiguous"; cand = L[L.agree >= 0.7]
    if len(cand):
        cams, lids = sorted(cand.cam_track.unique()), sorted(cand.lidar_track.unique()); M = np.full((len(cams), len(lids)), 1e3)
        for r in cand.itertuples(): M[cams.index(r.cam_track), lids.index(r.lidar_track)] = -r.agree
        ri, ci = linear_sum_assignment(M)
        for a, b in zip(ri, ci):
            if M[a, b] < 0:
                rivals = L[(L.cam_track == cams[a]) & (L.lidar_track != lids[b])].agree.max() if ((L.cam_track == cams[a]) & (L.lidar_track != lids[b])).any() else 0.0
                best = L[(L.cam_track == cams[a]) & (L.lidar_track == lids[b])].index[0]
                L.loc[best, "status"] = "linked" if -M[a, b] - rivals >= 0.1 else "ambiguous"
    return L


def assign_uid(links, cam_tracks, lidar_tracks, prefix):
    """person_uid = connected component of linked (camera track, lidar track) pairs; unmatched tracks keep their own uid."""
    par = {}
    def f(x):
        par.setdefault(x, x)
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for t in cam_tracks: f(("c", int(t)))
    for t in lidar_tracks: f(("l", int(t)))
    for r in links[links.status == "linked"].itertuples(): par[f(("c", int(r.cam_track)))] = f(("l", int(r.lidar_track)))
    roots = {}; uid = {}
    for k in list(par): uid[k] = roots.setdefault(f(k), f"{prefix}{len(roots)}")
    return uid
