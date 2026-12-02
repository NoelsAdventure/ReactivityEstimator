"""Heuristic person->robot label "Ours" (rule-v3 + veto). One implementation, used for the training labels and as a direct estimator.

    avoid = (A or B) and not veto
    A  near pass : constant-velocity predicted closest approach < 1.75 m AND closing on the robot > 0.1 m per row step
                   (velocities from the first 10 rows of the window; extrapolation from row 0 for up to 20 steps)
    B  head-on   : person speed >= 0.3 m/s AND velocity cosine with the robot < -0.7 AND distance < 5 m   (last 0.8 s of the window)
    veto         : body faces away from the robot (cos(body yaw - bearing to robot) < -0.5) OR no body observation
                   OR walking the robot's way (speed >= 0.3 m/s AND velocity cosine > 0.7)

Entry points
  near_pass(robot_xy, person_xy)                        part A on [..., 10, 2] arrays (robot frame of row 0)
  rule_v3_veto(near, speed, cos_v, dist, body_cos)      combine the parts (NaN body_cos = no body observation -> veto)
  survey_inputs(z, ee, ss, body, body_ok)               the five inputs for SocialNav-SUB survey windows
  heuristic_set_labels()                                labels of the 3,672 camera-matched heuristic people (the estimator's training set)
"""
import numpy as np

NEAR_CPA_M, NEAR_CLOSING_M_PER_STEP, NEAR_HORIZON_STEPS = 1.75, 0.1, 20
HEADON_SPEED, HEADON_COS, HEADON_DIST_M = 0.3, -0.7, 5.0
VETO_FACING_COS, SAMEWAY_COS = -0.5, 0.7
MOTION_SPAN_S = 0.8


def near_pass(robot_xy, person_xy):
    """Part A. robot_xy, person_xy: [..., 10, 2] on 10 consecutive rows, all observed. Velocity = (last - first) / 9 steps."""
    n = robot_xy.shape[-2] - 1
    rv = (robot_xy[..., -1, :] - robot_xy[..., 0, :]) / n; pv = (person_xy[..., -1, :] - person_xy[..., 0, :]) / n
    rel0 = person_xy[..., 0, :] - robot_xy[..., 0, :]; relv = pv - rv
    tc = np.clip(-(rel0 * relv).sum(-1) / ((relv * relv).sum(-1) + 1e-9), 0, NEAR_HORIZON_STEPS)
    cpa = np.linalg.norm(rel0 + relv * tc[..., None], axis=-1)
    closing = -(rel0 * relv).sum(-1) / (np.linalg.norm(rel0, axis=-1) + 1e-9)
    return (cpa < NEAR_CPA_M) & (closing > NEAR_CLOSING_M_PER_STEP)


def head_on(speed, cos_v, dist):
    return (speed >= HEADON_SPEED) & (cos_v < HEADON_COS) & (dist < HEADON_DIST_M)


def veto(body_cos, speed, cos_v):
    return np.isnan(body_cos) | (body_cos < VETO_FACING_COS) | ((speed >= HEADON_SPEED) & (cos_v > SAMEWAY_COS))


def rule_v3_veto(near, speed, cos_v, dist, body_cos):
    """1 = avoid. All inputs per person (arrays); body_cos NaN = no body observation."""
    return ((np.asarray(near).astype(bool) | head_on(speed, cos_v, dist)) & ~veto(body_cos, speed, cos_v)).astype(int)


def survey_inputs(z, ee, ss, body, body_ok):
    """near, speed (m/s), velocity cosine, distance (m), body facing cosine for survey people (window z, episode ee[i], slot ss[i]).
    near = part A on the first 10 rows; motion from the rows in the last 0.8 s; body facing at the last row with a body observation."""
    N = len(ee); near = np.zeros(N, bool); speed = np.zeros(N); cos_v = np.zeros(N); dist = np.zeros(N); body_cos = np.full(N, np.nan)
    for i, (e, s_) in enumerate(zip(ee, ss)):
        t = z["t_s"][e].astype(float); p = z["pos"][e, s_, :, :2].astype(float); r = z["robot"][e, :, :2].astype(float)
        near[i] = near_pass(z["robot"][e][None, :10, :2], z["pos"][e, s_][None, :10, :2])[0]
        k = int(np.where(t >= t[-1] - MOTION_SPAN_S)[0][0]); dt = t[-1] - t[k]; pv = (p[-1] - p[k]) / dt; rv = (r[-1] - r[k]) / dt
        speed[i] = np.linalg.norm(pv); cos_v[i] = (pv @ rv) / (np.linalg.norm(pv) * np.linalg.norm(rv) + 1e-6); dist[i] = np.linalg.norm(p[-1] - r[-1])
        ob = np.where(body_ok[e, s_])[0]
        if len(ob): j = ob[-1]; body_cos[i] = np.cos(body[e, s_, j] - np.arctan2(r[j, 1] - p[j, 1], r[j, 0] - p[j, 0]))
    return near, speed, cos_v, dist, body_cos


def heuristic_set_labels():
    """Labels of the 3,672 camera-matched heuristic people (behaviour_windows people that are STARS train+dev nodes).
    Returns dict: y (rule-v3 + veto, int), y_near (part A label as stored), ok (mask over behaviour_windows rows), mi (store node index of each row),
    body_cos (HMR 2.0, last observation in the 1.8 s window), info (counts)."""
    import pandas as pd
    from common import load_store, split_indices, target_nodes
    from scand_hst.mt.build_windows_vit import OUT_DEFAULT
    from scand_hst.mt.classify_behaviour import robot_feats
    from scand_hst.mt.retrack_vitdet import OUT as TRK
    z = np.load(OUT_DEFAULT / "behaviour_windows.npz"); meta = pd.read_parquet(OUT_DEFAULT / "behaviour_meta.parquet"); Bl = np.load(OUT_DEFAULT / "ft_eval" / "behaviour_latents.npz")
    st = load_store(); sp = split_indices(st); er, sl = [], []
    for k in ("train", "dev"):
        r, p, _ = target_nodes(st, sp[k]); er += list(r); sl += list(p)
    key = {(st["episode"][r], int(st["person_id"][r, p])): i for i, (r, p) in enumerate(zip(er, sl))}
    mi = np.array([key.get((e, int(p)), -1) for e, p in zip(meta.episode, meta.person)]); ok = mi >= 0
    y_near = (Bl["yp"][ok] == 0)                                    # part A label stored with the windows (near pass on the window)
    RF = robot_feats(z["target"], z["rec"], z["t0_ns"])[ok]; speed, cos_v, dist = RF[:, 5], RF[:, 11], RF[:, 0]
    body_cos = np.full(int(ok.sum()), np.nan); cache = {}
    for j, i in enumerate(np.where(ok)[0]):
        rec = int(z["rec"][i])
        if rec not in cache: d_ = pd.read_parquet(TRK / f"rec{rec}" / "tracks.parquet"); cache[rec] = {k_: g_.sort_values("t_ns") for k_, g_ in d_.groupby("vtrack")}
        tr_ = cache[rec].get(int(z["track"][i]))
        if tr_ is None: continue
        w = tr_[(tr_.t_ns >= z["t0_ns"][i]) & (tr_.t_ns <= z["t0_ns"][i] + int(1.8e9)) & np.isfinite(tr_.body_yaw)]
        if len(w): r_ = w.iloc[-1]; body_cos[j] = np.cos(r_.body_yaw + r_.rob_a - np.arctan2(r_.rob_y - r_.py, r_.rob_x - r_.px))
    y = rule_v3_veto(y_near, speed, cos_v, dist, body_cos); ho = head_on(speed, cos_v, dist); vt = veto(body_cos, speed, cos_v)
    info = {"rulev2_avoid": int(y_near.sum()), "added_by_headon": int((ho & ~y_near).sum()), "veto_people": int(vt.sum()), "removed_by_veto": int((y_near & vt).sum()),
            "no_body_yaw": int(np.isnan(body_cos).sum()), "facing_away": int((body_cos < VETO_FACING_COS).sum()), "same_direction": int(((speed >= HEADON_SPEED) & (cos_v > SAMEWAY_COS)).sum()), "v3veto_avoid": int(y.sum())}
    return {"y": y, "y_near": y_near.astype(int), "ok": ok, "mi": mi, "body_cos": body_cos, "info": info, "speed": speed, "cos_v": cos_v, "dist": dist}
