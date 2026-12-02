"""Visual cues of our estimator: how a person's body and head are turned relative to the robot and to their own walking direction.

Two feature sets (all angles as cos/sin, so they are continuous):
  camera_feats_heuristic  12 features for the 3,672 camera-matched heuristic people, from the HMR 2.0 body/head yaw of their camera track
  camera_feats_survey     the same 12 features for the SocialNav-SUB survey people, from their BlazePose body/head yaw (cues.npz)
      [body - bearing to robot] last frame and clip mean, [head - bearing] last frame and mean, [body - head] last frame, [body - walking direction] last frame
  cue_feats10             10 clip-averaged features + (callers append) the observed head/body shares; used by the survey cross-validation models
"""
import numpy as np


def circ_interp(tg, t, a):
    """Interpolate angles a(t) at times tg without wrap-around jumps."""
    return np.arctan2(np.interp(tg, t, np.sin(a)), np.interp(tg, t, np.cos(a)))


def camera_feats_heuristic(meta, z):
    """12 camera cue features per heuristic person (rows of behaviour_meta / behaviour_windows). Yaw in odom = HMR 2.0 yaw + robot heading;
    the 10 grid times are the window's GRID (0.2 s); positions = the window target rows."""
    import pandas as pd
    from scand_hst.mt.classify_behaviour import GRID
    from scand_hst.mt.retrack_vitdet import OUT as TRK
    F = np.zeros((len(meta), 12), np.float32); cache = {}
    for i, (rec, trk, t0, tgt) in enumerate(zip(z["rec"], z["track"], z["t0_ns"], z["target"])):
        key = (int(rec))
        if key not in cache:
            d = pd.read_parquet(TRK / f"rec{rec}" / "tracks.parquet").sort_values(["vtrack", "t_ns"]); cache[key] = {k: g for k, g in d.groupby("vtrack")}
        g = cache[key][int(trk)]; t = g.t_ns.values * 1e-9; tg = t0 * 1e-9 + GRID
        by = circ_interp(tg, t, np.nan_to_num(g.body_yaw.values) + g.rob_a.values); hy = circ_interp(tg, t, np.nan_to_num(g.head_yaw.values) + g.rob_a.values)
        px, py = tgt[:10, 0], tgt[:10, 1]; rx, ry = np.interp(tg, t, g.rob_x.values), np.interp(tg, t, g.rob_y.values)
        brg = np.arctan2(ry - py, rx - px); walk = np.arctan2(py[-1] - py[-5], px[-1] - px[-5])
        rel = [by - brg, hy - brg]
        F[i] = [np.cos(rel[0][-1]), np.sin(rel[0][-1]), np.cos(rel[1][-1]), np.sin(rel[1][-1]), np.cos(rel[0]).mean(), np.sin(rel[0]).mean(), np.cos(rel[1]).mean(), np.sin(rel[1]).mean(),
                np.cos(by[-1] - hy[-1]), np.sin(by[-1] - hy[-1]), np.cos(by[-1] - walk), np.sin(by[-1] - walk)]
    return F


def camera_feats_survey(z, ee, ss, head, body):
    """The same 12 features for survey people (episode ee[i], slot ss[i] of the survey windows z; head/body = BlazePose yaw arrays [E,P,T], NaN = unseen)."""
    N = len(ee); Fs = np.zeros((N, 12))
    for i, (e, s_) in enumerate(zip(ee, ss)):
        p = z["pos"][e, s_, :, :2]; r = z["robot"][e, :, :2]; brg = np.arctan2(r[:, 1] - p[:, 1], r[:, 0] - p[:, 0])
        k5 = max(0, len(p) - 1 - int(np.ceil(0.8 / max(z["t_s"][e][1] - z["t_s"][e][0], 1e-3)))); walk = np.arctan2(p[-1, 1] - p[k5, 1], p[-1, 0] - p[k5, 0])
        by, hy = body[e, s_], head[e, s_]
        def last(a): f = np.where(np.isfinite(a))[0]; return (a[f[-1]], f[-1]) if len(f) else (0.0, len(a) - 1)
        b_l, jb = last(by); h_l, jh = last(hy); rb = by - brg; rh = hy - brg
        mb = (np.nanmean(np.cos(rb)), np.nanmean(np.sin(rb))) if np.isfinite(rb).any() else (0.0, 0.0); mh = (np.nanmean(np.cos(rh)), np.nanmean(np.sin(rh))) if np.isfinite(rh).any() else (0.0, 0.0)
        Fs[i] = [np.cos(b_l - brg[jb]), np.sin(b_l - brg[jb]), np.cos(h_l - brg[jh]), np.sin(h_l - brg[jh]), mb[0], mb[1], mh[0], mh[1], np.cos(b_l - h_l), np.sin(b_l - h_l), np.cos(b_l - walk), np.sin(b_l - walk)]
    return Fs


def cue_feats10(head, body, hok, bok, pos, rob):
    """The 10 derived cue features (same as cue_arch_all399.py): mean cos/sin over observed steps of body and head yaw relative to the walking heading, head-body, head and body relative to the bearing to the robot; 0 where missing."""
    wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
    hd = pos[..., 2]; xy = pos[..., :2]; bearing = np.arctan2((rob[..., :2] - xy)[..., 1], (rob[..., :2] - xy)[..., 0]); F = np.zeros(head.shape[:2] + (10,), np.float32)
    def circ(delta, ok, k):
        n = ok.sum(-1); F[..., k] = np.where(ok, np.cos(delta), 0).sum(-1) / np.maximum(n, 1); F[..., k + 1] = np.where(ok, np.sin(delta), 0).sum(-1) / np.maximum(n, 1)
    circ(wrap(body - hd), bok, 0); circ(wrap(head - hd), hok, 2); circ(wrap(head - body), hok & bok, 4); circ(wrap(head - bearing), hok, 6); circ(wrap(body - bearing), bok, 8); return F
