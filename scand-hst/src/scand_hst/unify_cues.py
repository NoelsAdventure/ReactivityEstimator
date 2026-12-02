"""Unified observation table + visual cues + consistency checks (JRDB-Pose3D section 3.2 principles that transfer to BlazePose: temporal smoothness diagnostics, per-track limb consistency, orientation plausibility,
raw estimates kept next to a causal filtered version, observed vs predicted marked). SMPL fitting / PnP alignment to annotated 2D joints are NOT used.
Frames and units (also in reports/unified_schema.md): t_ns = bag record time (ns); *_odom = odom frame (m, x east-ish, y left, fixed per recording); *_robot = robot base frame at t (x forward, y left, m); yaw angles in rad.
Camera yaw psi (head_yaw_camera, body_yaw_camera) is the angle of the forward vector from camera +x (image right) toward camera +z (away); robot-frame angle = psi - pi/2 (verified against walking direction on STARS people, see
cue_convention.json); odom-frame angle = robot-frame angle + robot heading. Head yaw, body yaw and trajectory heading are SEPARATE columns; a missing value stays NaN and is never filled from another quantity."""
import numpy as np, pandas as pd
from . import match_core as mc
from . import unify_assoc as A

BONES = {"L_upper_arm": (11, 13), "L_forearm": (13, 15), "R_upper_arm": (12, 14), "R_forearm": (14, 16), "L_thigh": (23, 25), "L_shank": (25, 27), "R_thigh": (24, 26), "R_shank": (26, 28), "shoulder_width": (11, 12), "hip_width": (23, 24)}
BONE_TOL, YAW_JUMP_DEG, YAW_JUMP_DT, MIN_SPEED, EMA, FILL_MAX_S = 0.35, 100.0, 0.35, 0.3, 0.5, 0.3
wrap = A.wrap


def bone_flags(pose, vis_thr=0.5):
    """Per camera row: any limb length deviating > BONE_TOL from the track median (track = camera track id), plus the per-bone relative deviation. kp3d are metric hip-centred BlazePose world landmarks."""
    kp, vis, trk = pose["kp3d"], pose["vis"], pose["track"]; n = len(trk); dev = np.full((n, len(BONES)), np.nan, np.float32)
    for k, (a, b) in enumerate(BONES.values()):
        L = np.linalg.norm(kp[:, a] - kp[:, b], axis=1); ok = (vis[:, a] >= vis_thr) & (vis[:, b] >= vis_thr) & np.isfinite(L); L = np.where(ok, L, np.nan)
        med = pd.Series(L).groupby(trk).transform("median").values; dev[:, k] = (L - med) / med
    return np.nanmax(np.abs(dev), axis=1) > BONE_TOL, dev


def second_diff(pose, dt_max=0.35):
    """JRDB-Pose3D E_smooth analogue (a diagnostic, not an optimisation): mean ||X_{t+1} - 2 X_t + X_{t-1}|| over valid joints for consecutive rows of one camera track (metres)."""
    kp, trk, t = pose["kp3d"], pose["track"], pose["t_ns"]; out = np.full(len(trk), np.nan, np.float32)
    for tr, idx in pd.Series(np.arange(len(trk))).groupby(trk):
        i = np.sort(idx.values)
        for a, b, c in zip(i[:-2], i[1:-1], i[2:]):
            if (t[c] - t[a]) / 1e9 <= 2 * dt_max: out[b] = float(np.nanmean(np.linalg.norm(kp[c] - 2 * kp[b] + kp[a], axis=1)))
    return out


def build(rec, cam, ks, links, pose, cal):
    """Unified observations for one recording from the revised (jrmot_lite) links. Unmatched camera and lidar observations are kept (own person_uid, link_status 'unmatched'/'ambiguous')."""
    cam = cam.copy(); lk = links; uid = A.assign_uid(lk, cam.track.unique(), ks.kf_track.unique(), f"r{rec}_p")
    st = {(r.cam_track): r for r in lk.itertuples() if r.status == "linked"}; amb = set(lk[lk.status == "ambiguous"].cam_track)
    cam["person_uid"] = cam.track.map(lambda t: uid[("c", int(t))]); cam["link_status"] = np.where(cam.track.isin(st), "linked", np.where(cam.track.isin(amb), "ambiguous", "unmatched"))
    conf = {t: r.match_frac * r.mean_p for t, r in st.items()}; cam["link_confidence"] = cam.track.map(conf).fillna(0.0)
    # cues (camera rows only; row-aligned with camera_pose.npz)
    hy, by = cam.head_yaw_camera.values, cam.body_yaw_camera.values; x0, y0, a0 = mc.pose_at(rec, cam.t_ns.values.astype(float))
    cam["head_yaw_robot"] = wrap(hy - np.pi / 2); cam["body_yaw_robot"] = wrap(by - np.pi / 2); cam["head_yaw_odom"] = wrap(cam.head_yaw_robot + a0); cam["body_yaw_odom"] = wrap(cam.body_yaw_robot + a0)
    pose = dict(pose, track=cam.track.values, t_ns=cam.t_ns.values); bf, dev = bone_flags(pose); cam["bone_flag"] = bf; cam["pose_second_diff_m"] = second_diff(pose)
    cam = cam.sort_values(["track", "t_ns"]); dt = cam.groupby("track").t_ns.diff() / 1e9
    for nm in ("head", "body"):
        d = np.abs(wrap(cam[f"{nm}_yaw_robot"] - cam.groupby("track")[f"{nm}_yaw_robot"].shift())) ; cam[f"{nm}_yaw_jump"] = (np.rad2deg(d) > YAW_JUMP_DEG) & (dt <= YAW_JUMP_DT)
    # past-only filtered yaw (unit-vector EMA, fill <= FILL_MAX_S after the last observation, marked 'predicted'); raw columns are left untouched
    for nm in ("head", "body"):
        filt, src = np.full(len(cam), np.nan), np.array(["none"] * len(cam), dtype=object); v = cam[f"{nm}_yaw_robot"].values; tt = cam.t_ns.values; tr = cam.track.values; state, last_t, last_tr = None, None, None
        for i in range(len(cam)):
            if tr[i] != last_tr: state, last_t, last_tr = None, None, tr[i]
            if np.isfinite(v[i]):
                u = np.array([np.cos(v[i]), np.sin(v[i])]); state = u if state is None else EMA * u + (1 - EMA) * state; last_t = tt[i]; filt[i] = np.arctan2(state[1], state[0]); src[i] = "observed"
            elif state is not None and (tt[i] - last_t) / 1e9 <= FILL_MAX_S: filt[i] = np.arctan2(state[1], state[0]); src[i] = "predicted"
        cam[f"{nm}_yaw_robot_filt_pastonly"], cam[f"{nm}_filt_source"] = filt, src
    cam = cam.sort_values("cam_row").reset_index(drop=True)
    # trajectory heading of the linked lidar person, from the latest lidar state at or before the camera time (past only); separate column
    heading = np.full(len(cam), np.nan); sp = np.full(len(cam), np.nan); byk = {k: g.sort_values("t_ns") for k, g in ks.groupby("kf_track")}
    for tr, r in st.items():
        g = byk.get(int(r.lidar_track)); m = (cam.track.values == tr)
        if g is None: continue
        j = np.clip(np.searchsorted(g.t_ns.values, cam.t_ns.values[m], side="right") - 1, 0, len(g) - 1); ok = (cam.t_ns.values[m] - g.t_ns.values[j]) <= 0.3e9; vx, vy = g.vx.values[j], g.vy.values[j]; s = np.hypot(vx, vy)
        hh = np.where(ok & (s >= MIN_SPEED), np.arctan2(vy, vx), np.nan); heading[m], sp[m] = hh, np.where(ok, s, np.nan)
    cam["traj_heading_odom"], cam["traj_speed_mps"] = heading, sp
    # camera ground position (diagnostic only) in the robot frame, with the refit calibration
    dx, dy = cal[3], cal[4]; gx, gy = A.backproject(tuple(cal[:3]), cam.foot_u.values, cam.foot_v.values); gx, gy = gx + dx, gy + dy
    ok = cam.position_valid.values & np.isfinite(gx)
    camo = pd.DataFrame({"obs_id": "cam:" + str(rec) + ":" + cam.cam_row.astype(str), "rec": rec, "source": "camera", "source_row": cam.cam_row, "orig_track": cam.track, "orig_track_kind": "bytetrack", "person_uid": cam.person_uid, "link_status": cam.link_status,
                         "link_confidence": cam.link_confidence, "t_ns": cam.t_ns, "frame_or_scan": cam.frame, "box_u0": cam.x0, "box_v0": cam.y0, "box_u1": cam.x1, "box_v1": cam.y1, "det_conf": cam.conf, "truncated_bottom": cam.truncated_bottom, "truncated_side": cam.truncated_side,
                         "x_robot": np.where(ok, gx, np.nan), "y_robot": np.where(ok, gy, np.nan), "position_valid": ok, "pos_origin": "camera_ground_plane_diagnostic", "position_kind": "observed",
                         "skel_row": np.where(cam.pose_detected, cam.cam_row, -1), "pose_detected": cam.pose_detected, "head_valid": cam.head_valid, "body_valid": cam.body_valid, "head_yaw_camera": cam.head_yaw_camera, "body_yaw_camera": cam.body_yaw_camera,
                         "head_yaw_robot": cam.head_yaw_robot, "body_yaw_robot": cam.body_yaw_robot, "head_yaw_odom": cam.head_yaw_odom, "body_yaw_odom": cam.body_yaw_odom, "head_yaw_robot_filt_pastonly": cam.head_yaw_robot_filt_pastonly, "head_filt_source": cam.head_filt_source,
                         "body_yaw_robot_filt_pastonly": cam.body_yaw_robot_filt_pastonly, "body_filt_source": cam.body_filt_source, "traj_heading_odom": cam.traj_heading_odom, "traj_speed_mps": cam.traj_speed_mps,
                         "bone_flag": cam.bone_flag, "pose_second_diff_m": cam.pose_second_diff_m, "head_yaw_jump": cam.head_yaw_jump, "body_yaw_jump": cam.body_yaw_jump})
    ks = ks.copy(); ks["person_uid"] = ks.kf_track.map(lambda t: uid[("l", int(t))]); lstat = {int(r.lidar_track): r for r in lk[lk.status == "linked"].itertuples()}
    ks["link_status"] = np.where(ks.kf_track.isin(lstat), "linked", "unmatched"); ks["link_confidence"] = ks.kf_track.map({k: r.match_frac * r.mean_p for k, r in lstat.items()}).fillna(0.0)
    xr, yr = np.zeros(len(ks)), np.zeros(len(ks))
    for t, idx in ks.groupby("t_ns").groups.items():
        a, b = A.to_robot(rec, t, ks.loc[idx, "x_odom"].values, ks.loc[idx, "y_odom"].values); xr[ks.index.get_indexer(idx)], yr[ks.index.get_indexer(idx)] = a, b
    sp_l = np.hypot(ks.vx, ks.vy)
    lido = pd.DataFrame({"obs_id": "lid:" + str(rec) + ":" + ks.index.astype(str), "rec": rec, "source": "lidar", "source_row": ks.index, "orig_track": ks.kf_track, "orig_track_kind": "kalman_voxelnext", "person_uid": ks.person_uid, "link_status": ks.link_status,
                         "link_confidence": ks.link_confidence, "t_ns": ks.t_ns, "frame_or_scan": ks.scan, "x_odom": ks.x_odom, "y_odom": ks.y_odom, "x_robot": xr, "y_robot": yr, "sigma_pos_m": ks.sigma_pos, "position_valid": True, "pos_origin": "lidar_kalman_state",
                         "position_kind": ks.source, "traj_heading_odom": np.where(sp_l >= MIN_SPEED, np.arctan2(ks.vy, ks.vx), np.nan), "traj_speed_mps": sp_l})
    return pd.concat([camo, lido], ignore_index=True), uid
