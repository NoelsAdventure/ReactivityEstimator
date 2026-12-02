"""Fit camera parameters so that our estimates reproduce the released SNS positions, and test them HELD OUT: leave-one-recording-out over the 15 recordings (the fit never sees the recording it is scored on).
Targets: SNS (x, y) in the robot frame at step 0 (observations.csv, SNS fields as in sns_pos_compare). Loss: Huber (delta 0.5 m) on the horizontal error, L-BFGS-B from the current values.
  fp   foot point of the SNS box (bottom centre): parameters camera height h, pitch, yaw            [current: lidar-fitted 3-parameter model]
  hmr2 HMR2 translation + pelvis: parameters depth scale k (current fx/f_virt), pitch, yaw
Variants: fp: h+pitch+yaw | pitch+yaw (h fixed);  hmr2: k+pitch+yaw | k only | pitch+yaw only.  Bias/spread of the fitted values across the 15 folds is reported.
Usage: python -m scand_hst.sns_pos_calib [raw_csv tag] -> reports/sns_pos/calib_<tag>.json / .md"""
import json, sys
import numpy as np, pandas as pd
from scipy.optimize import minimize
from . import match_core as mc
from .calib_k import K, backproject
from .sns_pos_compare import OUT
from .sns_det_refs import OUT as DET

B = DET.parents[2] / "datasets/scand_stars_aligned/v0_pilot/sns_all/rows"
RAW = sys.argv[1] if len(sys.argv) > 1 else "hmr2_raw.csv"; TAG = sys.argv[2] if len(sys.argv) > 2 else "hmr2b"


def huber(e, d=0.5): return float(np.where(e < d, 0.5 * e ** 2, d * (e - 0.5 * d)).mean())


def prep():
    obs = pd.read_csv(OUT / "observations.csv"); raw = pd.read_csv(OUT / RAW); keep = ["clip", "tid", "step", "tx", "ty", "tz", "pel_x", "pel_y", "pel_z", "f_virt"]
    d = obs[["clip", "recording", "tid", "step", "t_ns", "x0", "y0", "x1", "y1", "trunc_bottom", "sns_x", "sns_y"]].merge(raw[keep], on=["clip", "tid", "step"], how="left"); match = pd.read_csv(DET / "bagframes/match.csv"); ref = {}
    for clip in d["clip"].unique():
        rec = int(clip.split("_")[0]); t0 = np.sort(pd.read_parquet(B / f"{clip}.parquet").bag_ns.unique()).astype(np.int64)[0] + int(round(match[(match["clip"] == clip) & (match.step == 0)].dt_ms.iloc[0] * 1e6)); ref[clip] = [float(v) for v in mc.pose_at(rec, float(t0))]
    pose = np.zeros((len(d), 3)); r0 = np.zeros((len(d), 3))
    for clip, g in d.groupby("clip"):
        rec = int(clip.split("_")[0]); x, y, a = mc.pose_at(rec, g.t_ns.values.astype(float)); pose[g.index.values] = np.stack([x, y, a], 1); r0[g.index.values] = ref[clip]
    return d, pose, r0


def to_clip(rx, ry, pose, r0):
    x = pose[:, 0] + np.cos(pose[:, 2]) * rx - np.sin(pose[:, 2]) * ry; y = pose[:, 1] + np.sin(pose[:, 2]) * rx + np.cos(pose[:, 2]) * ry; dx, dy = x - r0[:, 0], y - r0[:, 1]; c, s = np.cos(r0[:, 2]), np.sin(r0[:, 2]); return c * dx + s * dy, -s * dx + c * dy


def robot_fp(p, d):
    h, pitch, yaw = p; rx, ry = backproject((h, pitch, yaw), ((d.x0 + d.x1) / 2).values, d.y1.values); return np.array(rx).ravel(), np.array(ry).ravel()


def robot_hmr2(p, d):
    k, pitch, yaw = p; X, Y, Z = d.tx.values + d.pel_x.values, d.ty.values + d.pel_y.values, k * d.tz.values + d.pel_z.values
    xr = -Y * np.sin(pitch) + Z * np.cos(pitch); yr = -X; return np.cos(yaw) * xr - np.sin(yaw) * yr, np.sin(yaw) * xr + np.cos(yaw) * yr


def errs(model, p, d, pose, r0):
    rx, ry = (robot_fp if model == "fp" else robot_hmr2)(p, d); x, y = to_clip(rx, ry, pose, r0); ex, ey = x - d.sns_x.values, y - d.sns_y.values; c, s = np.cos(pose[:, 2] - r0[:, 2]), np.sin(pose[:, 2] - r0[:, 2])
    return np.hypot(ex, ey), c * ex + s * ey, -s * ex + c * ey


def fit(model, free, p0, d, pose, r0):
    p0 = np.array(p0, float); idx = [i for i, f in enumerate(free) if f]
    def f(v):
        p = p0.copy(); p[idx] = v; e = errs(model, p, d, pose, r0)[0]; e = e[np.isfinite(e)]; return huber(e) if len(e) else 1e9
    r = minimize(f, p0[idx], method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-9, maxiter=4000)); p = p0.copy(); p[idx] = r.x; return p


def stats(e, f, l):
    k = np.isfinite(e); return dict(n=int(k.sum()), median=float(np.median(e[k])), p90=float(np.quantile(e[k], 0.9)), fwd_bias_median=float(np.median(f[k])), lat_bias_median=float(np.median(l[k])))


if __name__ == "__main__":
    d, pose, r0 = prep(); k0 = K["fx"] / float(d.f_virt.dropna().iloc[0]); cal0 = mc._lidar_cal(); recs = sorted(d.recording.unique()); vis = (d.trunc_bottom == 0).values
    VAR = [("fp", "current (lidar-fitted h, pitch, yaw)", (False, False, False), cal0), ("fp", "fit h+pitch+yaw", (True, True, True), cal0), ("fp", "fit pitch+yaw", (False, True, True), cal0),
           ("hmr2", "current (k = fx/f_virt, lidar pitch, yaw)", (False, False, False), (k0, cal0[1], cal0[2])), ("hmr2", "fit k+pitch+yaw", (True, True, True), (k0, cal0[1], cal0[2])), ("hmr2", "fit k only", (True, False, False), (k0, cal0[1], cal0[2])),
           ("hmr2", "fit pitch+yaw only", (False, True, True), (k0, cal0[1], cal0[2]))]
    res = []; L = [f"### held-out (leave-one-recording-out) agreement with released SNS positions, raw estimates, tag {TAG}", "| model | parameters | median m | p90 m | fwd bias (median) | lat bias (median) | fitted parameters (all data) | parameter spread over folds (sd) |", "|---|---|---|---|---|---|---|---|"]
    for model, name, free, p0 in VAR:
        E = [np.full(len(d), np.nan) for _ in range(3)]; ps = []
        for r in recs:
            tr = (d.recording != r).values; te = ~tr
            p = fit(model, free, p0, d[tr].reset_index(drop=True), pose[tr], r0[tr]) if any(free) else np.array(p0, float); ps.append(p)
            e = errs(model, p, d[te].reset_index(drop=True), pose[te], r0[te])
            for i in range(3): E[i][te] = e[i]
        pall = fit(model, free, p0, d, pose, r0) if any(free) else np.array(p0, float); s = stats(*E); sv = stats(*[np.where(vis, x, np.nan) for x in E])
        pn = ("h, pitch, yaw" if model == "fp" else "k, pitch, yaw"); fmt = lambda p: ", ".join(f"{v:.4f}" for v in p); spread = fmt(np.std(ps, 0)) if any(free) else "-"
        res.append(dict(model=model, variant=name, free=list(free), heldout=s, heldout_bottom_visible=sv, fitted_all=[float(v) for v in pall], fold_sd=[float(v) for v in np.std(ps, 0)])); L.append(f"| {model} | {name} | {s['median']:.3f} | {s['p90']:.3f} | {s['fwd_bias_median']:+.3f} | {s['lat_bias_median']:+.3f} | {pn} = {fmt(pall)} | {spread} |")
    (OUT / f"calib_{TAG}.json").write_text(json.dumps(res, indent=1)); (OUT / f"calib_{TAG}.md").write_text("\n".join(L)); print("\n".join(L))
