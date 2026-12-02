"""Agreement of our person positions with the RELEASED SNS positions, on the SNS boxes / tracking ids and the pixel-matched SCAND bag frames.
Frames: step s of a clip = SNS JPEG start+s = bag frame found by pixel matching (reports/sns_det/bagframes/match.csv; bag time = rows bag_ns[s] + dt_ms). Odometry (match_core.pose_at) is read at that bag time.
SNS positions: track_id_to_object_trajectory[tid][k].center_x/center_y, metres, robot frame of step 0 (x forward, y left), same entry as the box and timestep (checked on the pilot: overlays + top-down).
All estimates are expressed in that frame: robot frame at the frame time -> odom -> robot frame at the bag time of step 0.
Methods: fp = foot point (bottom-centre pixel of the SNS box) back-projected with the ground-plane model used by the whole pipeline (calib_k.backproject, lidar-fitted height/pitch/yaw, provided K);
         yolo = cached YOLO12m+ByteTrack camera rows (v1_bulk/rec<N>/camera_people.parquet) at the EXACT bag time; the cached track is mapped to the SNS id by box IoU >= 0.5 at the exact times (majority vote), the cached foot point goes through the same model (rows with a cut-off box bottom are dropped as in fuse_tracks.camera_xy_odom);
         hmr2 = HMR2.0b on the SNS boxes (sns_hmr2_run.py): cam_crop_to_full gives the camera-frame translation at HMR2's virtual focal length f_virt = 5000/256*1280 = 25,000 px; the SCAND camera has fx = 623.31 px, so only the DEPTH tz is scaled by fx/f_virt (tx and ty are metric offsets 2*(pixel offset)/bs + pred_cam_xy, independent of the focal length;
                depth = 2 f / (box size * pred_cam scale) at the true focal length). Location = SMPL pelvis (keypoint 39, model frame, metres, camera axes) added to that root translation. Camera frame (X right, Y down, Z forward) -> robot frame with the same pitch/yaw as the foot point
                (x_r = -Y sin p + Z cos p, y_r = -X; then yaw), so its horizontal position needs no camera height.
Error = estimate - SNS, horizontal norm; signed bias in the robot frame at the frame time (forward = x, lateral = y left). Smoothing: centred 3-step mean over the person's observations (same setting for every method).
Usage: python -m scand_hst.sns_pos_compare [--pilot] -> reports/sns_pos/observations.csv, summary.md, summary.json (pilot: pilot_*.png)"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from . import match_core as mc
from .calib_k import backproject, project
from .sns_det_refs import DATA, OUT as DET
from .sns_det_score import iou_mat

OUT = DET.parent / "sns_pos"; B = DET.parents[2] / "datasets/scand_stars_aligned/v0_pilot/sns_all/rows"; H = 720; TRUNC_Y = 700   # SNS boxes whose bottom sits at the image edge end at y 705-712 (not 719), so "bottom cut off" means y1 >= 700


REF = {}


def to_frame0(rec, t, xy_robot, ref):
    """robot-frame points (n,2) at times t (n,) -> robot frame at the pose `ref` = (x0, y0, a0)."""
    x, y, a = mc.pose_at(rec, t.astype(float)); xo = x + np.cos(a) * xy_robot[:, 0] - np.sin(a) * xy_robot[:, 1]; yo = y + np.sin(a) * xy_robot[:, 0] + np.cos(a) * xy_robot[:, 1]
    dx, dy = xo - ref[0], yo - ref[1]; c, s = np.cos(ref[2]), np.sin(ref[2]); return np.stack([c * dx + s * dy, -s * dx + c * dy], 1)


def build(clips):
    cal = mc._lidar_cal(); match = pd.read_csv(DET / "bagframes/match.csv"); refs = pd.read_csv(DET / "refs.csv"); out = []; cams = {}
    for clip in clips:
        rec = int(clip.split("_")[0]); L = json.loads((DATA / f"prompts/{clip}/{clip}_localized_obj_coords.json").read_text()); lab = L["tracking_id_to_annotated_label_id"]; tr = L["track_id_to_object_trajectory"]
        t0 = np.sort(pd.read_parquet(B / f"{clip}.parquet").bag_ns.unique()).astype(np.int64); m = match[match["clip"] == clip].sort_values("step"); t = t0 + np.round(m.dt_ms.values * 1e6).astype(np.int64)
        x0, y0, a0 = (float(v) for v in mc.pose_at(rec, float(t[0]))); ref = (x0, y0, a0); REF[clip] = ref
        if rec not in cams: cams[rec] = pd.read_parquet(mc.BULK / f"rec{rec}/camera_people.parquet")
        cam = cams[rec]
        for tid, lid in lab.items():
            ent = {int(e["timestep"]): e for e in tr[tid]}
            rows = []
            for s, e in sorted(ent.items()):
                bx = [float(v) for v in e["bbox"]]; ts = int(t[s]); u, v = (bx[0] + bx[2]) / 2, bx[3]; fx, fy = (np.array(a).ravel()[0] for a in backproject(cal, np.array([u]), np.array([v])))
                xa, ya, aa = (float(q) for q in mc.pose_at(rec, float(ts)))
                rows.append(dict(clip=clip, recording=rec, person=int(lid), tid=int(tid), step=s, t_ns=ts, x0=bx[0], y0=bx[1], x1=bx[2], y1=bx[3], trunc_bottom=int(bx[3] >= TRUNC_Y), rel_yaw=aa - a0,
                                 sns_x=float(e["center_x"]), sns_y=float(e["center_y"]), fp_rx=fx, fp_ry=fy))
            d = pd.DataFrame(rows); ok = np.isfinite(d.fp_rx.values); fp = np.full((len(d), 2), np.nan)
            if ok.any(): fp[ok] = to_frame0(rec, d.t_ns.values[ok], d[["fp_rx", "fp_ry"]].values[ok], ref)
            d["fp_x"], d["fp_y"] = fp[:, 0], fp[:, 1]
            # cached YOLO + ByteTrack at the exact bag time
            votes = {}; hit = []
            for r in d.itertuples():
                c = cam[cam.t_ns == r.t_ns]
                if len(c): M = iou_mat(np.array([[r.x0, r.y0, r.x1, r.y1]]), c[["x0", "y0", "x1", "y1"]].values)[0]; j = int(np.argmax(M)); hit.append((r.step, int(c.iloc[j].track), float(M[j]))); votes[int(c.iloc[j].track)] = votes.get(int(c.iloc[j].track), 0) + (M[j] >= 0.5)
            trk = max(votes, key=votes.get) if votes and max(votes.values()) > 0 else None; d["yolo_track"] = trk if trk is not None else -1; d["cache_frame_present"] = d.step.isin([h[0] for h in hit]).astype(int)
            yx = np.full((len(d), 2), np.nan); yi = np.full(len(d), np.nan)
            if trk is not None:
                ct = cam[(cam.track == trk) & ~cam.truncated_bottom]
                for i, r in enumerate(d.itertuples()):
                    c = ct[ct.t_ns == r.t_ns]
                    if len(c):
                        c = c.iloc[0]; px, py = (np.array(a).ravel()[0] for a in backproject(cal, np.array([c.foot_u]), np.array([c.foot_v])))
                        if np.isfinite(px): yx[i] = to_frame0(rec, np.array([r.t_ns]), np.array([[px, py]]), ref)[0]; yi[i] = iou_mat(np.array([[r.x0, r.y0, r.x1, r.y1]]), np.array([[c.x0, c.y0, c.x1, c.y1]]))[0, 0]
            d["yolo_x"], d["yolo_y"], d["yolo_iou"] = yx[:, 0], yx[:, 1], yi
            out.append(d)
    return pd.concat(out, ignore_index=True)


def add_hmr2(df, raw):
    from .calib_k import K
    h, pitch, yaw = mc._lidar_cal(); d = df.merge(raw, on=["clip", "tid", "step"], how="left", suffixes=("", "_h")); sc = K["fx"] / d.f_virt.values
    X, Y, Z = d.tx.values + d.pel_x.values, d.ty.values + d.pel_y.values, sc * d.tz.values + d.pel_z.values   # tx, ty = 2*(pixel offset)/bs + pred_cam offset are already metres and focal-independent; only the depth tz = 2 f / bs scales with the focal length
    xr = -Y * np.sin(pitch) + Z * np.cos(pitch); yr = -X; rx = np.cos(yaw) * xr - np.sin(yaw) * yr; ry = np.sin(yaw) * xr + np.cos(yaw) * yr; d["hmr2_rx"], d["hmr2_ry"], d["hmr2_depth_z"] = rx, ry, Z; hx = np.full((len(d), 2), np.nan)
    for clip, g in d.groupby("clip"):
        rec = int(clip.split("_")[0])
        ok = np.isfinite(g.hmr2_rx.values)
        if ok.any():
            # reference pose: bag time of step 0 of the clip (same as the other methods): the person's own step-0 row may not exist, so rebuild it from the match table
            hx[g.index.values[ok]] = to_frame0(rec, g.t_ns.values[ok], g[["hmr2_rx", "hmr2_ry"]].values[ok], REF[clip])
    d["hmr2_x"], d["hmr2_y"] = hx[:, 0], hx[:, 1]; return d.drop(columns=["person_h"], errors="ignore")


def smooth(df, cols):
    """centred 3-step mean over a person's observations that exist at steps s-1, s, s+1 (NaN stays NaN if the centre value is NaN)."""
    for c in cols:
        for ax in "xy": df[f"{c}_{ax}_sm"] = np.nan
        for _, g in df.groupby(["clip", "tid"]):
            g = g.sort_values("step"); st = g.step.values
            for ax in "xy":
                v = g[f"{c}_{ax}"].values; r = np.full(len(g), np.nan)
                for i, s in enumerate(st):
                    if not np.isfinite(v[i]): continue
                    w = [v[j] for j in range(len(g)) if abs(st[j] - s) <= 1 and np.isfinite(v[j])]; r[i] = np.mean(w)
                df.loc[g.index, f"{c}_{ax}_sm"] = r
    return df


def errs(df, c, sm=False):
    sfx = "_sm" if sm else ""; ex, ey = df[f"{c}_x{sfx}"] - df.sns_x, df[f"{c}_y{sfx}"] - df.sns_y; ca, sa = np.cos(df.rel_yaw), np.sin(df.rel_yaw)   # clip-frame error -> robot frame at the frame time (rotate by -rel_yaw)
    return np.hypot(ex, ey), ca * ex + sa * ey, -sa * ex + ca * ey


def stat(df, c, mask, sm=False):
    e, f, l = errs(df, c, sm); k = mask & np.isfinite(e); e, f, l = e[k], f[k], l[k]
    if k.sum() == 0: return dict(n_obs=0, n_people=0)
    return dict(n_obs=int(k.sum()), n_people=int(df[k].groupby(["clip", "tid"]).ngroups), median=float(e.median()), p90=float(e.quantile(0.9)), mean=float(e.mean()), fwd_bias_median=float(f.median()), lat_bias_median=float(l.median()), fwd_bias_mean=float(f.mean()), lat_bias_mean=float(l.mean()))


def paired(df, a, b, mask, sm=False, B=2000):
    """error(a) - error(b) on the observations in mask: median, share where a is closer, clip-cluster bootstrap 95% interval of the median difference."""
    ea, _, _ = errs(df, a, sm); eb, _, _ = errs(df, b, sm); k = mask & np.isfinite(ea) & np.isfinite(eb); d = (ea - eb)[k]; cl = df.loc[k, "clip"].values
    if k.sum() == 0: return {}
    groups = {c: d.values[cl == c] for c in np.unique(cl)}; keys = list(groups); rng = np.random.default_rng(0); bs = []
    for _ in range(B): bs.append(np.median(np.concatenate([groups[keys[i]] for i in rng.integers(0, len(keys), len(keys))])))
    return dict(n_obs=int(k.sum()), median_diff=float(np.median(d)), share_a_closer=float((d < 0).mean()), boot95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


def summary(df):
    df = smooth(df, ["fp", "yolo"] + (["hmr2"] if "hmr2_x" in df else [])); has_h = "hmr2_x" in df
    res = {"observations": len(df), "people": int(df.groupby(["clip", "tid"]).ngroups), "clips": int(df["clip"].nunique()), "fp_valid": int(np.isfinite(df.fp_x).sum()), "fp_trunc_bottom": int(df.trunc_bottom.sum()), "yolo_cache_frame_present": int(df.cache_frame_present.sum()),
           "yolo_track_mapped_people": int(df[df.yolo_track >= 0].groupby(["clip", "tid"]).ngroups), "yolo_valid": int(np.isfinite(df.yolo_x).sum())}
    if has_h: res["hmr2_valid"] = int(np.isfinite(df.hmr2_x).sum())
    F, Y = np.isfinite(df.fp_x), np.isfinite(df.yolo_x); Hh = np.isfinite(df.hmr2_x) if has_h else F & False; vis = df.trunc_bottom == 0
    sets = {"all valid": None, "bottom visible": vis}
    for tag, sm in (("raw", False), ("smoothed", True)):
        r = {"fp_all": stat(df, "fp", F, sm), "fp_bottom_visible": stat(df, "fp", F & vis, sm), "yolo_all": stat(df, "yolo", Y, sm), "common_fp_yolo": {"fp": stat(df, "fp", F & Y, sm), "yolo": stat(df, "yolo", F & Y, sm)}}
        if has_h:
            r["hmr2_all"] = stat(df, "hmr2", Hh, sm); r["hmr2_bottom_visible"] = stat(df, "hmr2", Hh & vis, sm); r["same_box_fp_hmr2"] = {"fp": stat(df, "fp", F & Hh, sm), "hmr2": stat(df, "hmr2", F & Hh, sm), "paired_hmr2_minus_fp": paired(df, "hmr2", "fp", F & Hh, sm)}
            r["same_box_bottom_visible"] = {"fp": stat(df, "fp", F & Hh & vis, sm), "hmr2": stat(df, "hmr2", F & Hh & vis, sm), "paired_hmr2_minus_fp": paired(df, "hmr2", "fp", F & Hh & vis, sm)}
            r["three_way_common"] = {m: stat(df, m, F & Hh & Y, sm) for m in ("fp", "hmr2", "yolo")}; r["three_way_paired_hmr2_minus_fp"] = paired(df, "hmr2", "fp", F & Hh & Y, sm)
        res[tag] = r
    return df, res


def table(res):
    L = []
    for tag in ("raw", "smoothed"):
        L += [f"### {tag}", "| set | method | people | obs | median m | p90 m | fwd bias (median/mean) | lat bias (median/mean) |", "|---|---|---|---|---|---|---|---|"]
        def row(name, m, s):
            if s.get("n_obs", 0) == 0: return
            L.append(f"| {name} | {m} | {s['n_people']} | {s['n_obs']} | {s['median']:.2f} | {s['p90']:.2f} | {s['fwd_bias_median']:+.2f} / {s['fwd_bias_mean']:+.2f} | {s['lat_bias_median']:+.2f} / {s['lat_bias_mean']:+.2f} |")
        r = res[tag]; N = {"fp": "foot point (SNS boxes)", "hmr2": "HMR2.0b (SNS boxes)", "yolo": "YOLO12m+ByteTrack (cached)"}
        row("all valid", N["fp"], r["fp_all"]); row("bottom visible", N["fp"], r["fp_bottom_visible"])
        if "hmr2_all" in r: row("all valid", N["hmr2"], r["hmr2_all"]); row("bottom visible", N["hmr2"], r["hmr2_bottom_visible"])
        row("all valid (cached)", N["yolo"], r["yolo_all"])
        if "same_box_fp_hmr2" in r:
            for m in ("fp", "hmr2"): row("same boxes, shared obs", N[m], r["same_box_fp_hmr2"][m])
            for m in ("fp", "hmr2"): row("same boxes, shared, bottom visible", N[m], r["same_box_bottom_visible"][m])
            for m in ("fp", "hmr2", "yolo"): row("three-way common", N[m], r["three_way_common"][m])
        else:
            for m in ("fp", "yolo"): row("common fp&yolo", N[m], r["common_fp_yolo"][m])
        L.append("")
        if "same_box_fp_hmr2" in r:
            for nm, k in (("same boxes, shared obs", r["same_box_fp_hmr2"]["paired_hmr2_minus_fp"]), ("shared, bottom visible", r["same_box_bottom_visible"]["paired_hmr2_minus_fp"]), ("three-way common", r["three_way_paired_hmr2_minus_fp"])):
                if k: L.append(f"paired (HMR2 error minus foot-point error), {nm}: n={k['n_obs']}, median diff {k['median_diff']:+.3f} m, HMR2 closer in {k['share_a_closer']:.0%} of observations, clip-bootstrap 95% [{k['boot95'][0]:+.3f}, {k['boot95'][1]:+.3f}] m")
            L.append("")
    return "\n".join(L)


def pilot_plots(df, clip="101_Spot_1_155"):
    import cv2, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    d = df[df["clip"] == clip]; cal = mc._lidar_cal(); rec = int(clip.split("_")[0]); fig, ax = plt.subplots(1, 1, figsize=(8, 8)); cols = plt.cm.tab10.colors
    for i, (tid, g) in enumerate(d.groupby("tid")):
        c = cols[i % 10]; ax.plot(g.sns_x, g.sns_y, "-o", color=c, label=f"tid {tid} SNS", ms=5); ax.plot(g.fp_x, g.fp_y, "--s", color=c, ms=4, mfc="none"); ax.plot(g.yolo_x, g.yolo_y, ":^", color=c, ms=6, mfc="none")
        if "hmr2_x" in g: ax.plot(g.hmr2_x, g.hmr2_y, "-.D", color=c, ms=4, mfc="none")
    ax.set_xlabel("x forward (m), robot frame at step 0"); ax.set_ylabel("y left (m)"); ax.set_aspect("equal"); ax.grid(alpha=.3); ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1.0), title="solid circles = SNS, dashed squares = foot point on SNS boxes, dotted triangles = cached YOLO, dash-dot diamonds = HMR2")
    ax.set_title(f"{clip}: positions in the robot frame at step 0"); fig.savefig(OUT / "pilot_topdown.png", dpi=110, bbox_inches="tight"); plt.close(fig)
    t0 = d[d.step == 0].t_ns.iloc[0]; x0, y0, a0 = (float(v) for v in mc.pose_at(rec, float(t0))); ims = []
    for s in (0, 4, 9):
        im = cv2.imread(str(DET / "bagframes" / clip / f"{s}.jpg"))
        for r in d[d.step == s].itertuples():
            cv2.rectangle(im, (int(r.x0), int(r.y0)), (int(r.x1), int(r.y1)), (255, 255, 255), 3)
            xa, ya, aa = (float(q) for q in mc.pose_at(rec, float(r.t_ns))); wx = x0 + np.cos(a0) * r.sns_x - np.sin(a0) * r.sns_y; wy = y0 + np.sin(a0) * r.sns_x + np.cos(a0) * r.sns_y   # SNS position -> odom -> robot frame now -> pixel
            dx, dy = wx - xa, wy - ya; rx, ry = np.cos(aa) * dx + np.sin(aa) * dy, -np.sin(aa) * dx + np.cos(aa) * dy; pu, pv = project(cal, rx, ry)
            cv2.circle(im, (int(pu), int(pv)), 9, (60, 220, 90), -1); cv2.circle(im, (int((r.x0 + r.x1) / 2), int(r.y1)), 9, (220, 60, 220), 2)
            cv2.putText(im, f"tid {r.tid}", (int(r.x0), max(20, int(r.y0) - 6)), 0, 0.8, (255, 255, 0), 2)
        cv2.putText(im, f"{clip} step {s}: white = SNS box, green dot = SNS position projected, magenta ring = box bottom-centre", (10, 28), 0, 0.7, (0, 255, 255), 2); ims.append(cv2.resize(im, (960, 540)))
    cv2.imwrite(str(OUT / "pilot_overlays.jpg"), np.vstack(ims))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); allc = sorted(p.name for p in (DATA / "prompts").iterdir() if (p / f"{p.name}_localized_obj_coords.json").exists())
    pilot = "--pilot" in sys.argv; df = build(["101_Spot_1_155"] if pilot else allc); hf = OUT / ("hmr2_raw_101_Spot_1_155.csv" if pilot else "hmr2_raw.csv")
    if hf.exists() and "--no-hmr2" not in sys.argv: df = add_hmr2(df, pd.read_csv(hf))
    df, res = summary(df)
    if pilot: pilot_plots(df); print(df[["tid", "step", "sns_x", "sns_y", "fp_x", "fp_y", "yolo_x", "yolo_y"]].round(2).to_string())
    else: df.to_csv(OUT / "observations.csv", index=False); (OUT / "summary.json").write_text(json.dumps(res, indent=1))
    md = table(res); (OUT / ("pilot_summary.md" if pilot else "summary.md")).write_text(md); print({k: v for k, v in res.items() if not isinstance(v, dict)}); print(md)
