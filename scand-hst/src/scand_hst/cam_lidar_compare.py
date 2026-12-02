"""Score foot-point projection and HMR2.0b, both on the SAME YOLO12m+ByteTrack boxes / frames / tracks, against the LiDAR detections they are paired with (cam_lidar_pair.py: image-overlap pairing, one LiDAR track per camera track).
Observation = one paired frame match: YOLO box at the camera frame time, LiDAR detection (VoxelNeXt, confirmed Kalman track) at the nearest scan (|dt| <= 50 ms). Estimates are put in the odom frame at their own times and compared with the LiDAR detection centre; fwd/lat error is rotated into the robot frame at the camera time (forward = x, lateral = y left, signed = estimate - LiDAR).
fp   = bottom-centre pixel of the cached box through the pipeline ground-plane model (match_core._lidar_cal: lidar-fitted height, pitch, yaw; provided K); rows with a cut-off box bottom or no ground intersection or range > 30 m are invalid (as in fuse_tracks / the 2C store).
hmr2 = HMR2.0b translation at f_virt rescaled in depth by fx/f_virt, plus the SMPL pelvis; camera -> robot with the same pitch/yaw (sns_pos_compare.add_hmr2). Valid whenever HMR2 ran (also for cut-off boxes).
Main comparison = common subset (both valid). Distance = LiDAR range from the robot (m). Constant-offset variant: fwd/lat offsets of each method estimated on the OTHER recordings (leave-one-recording-out) and subtracted.
Usage: python -m scand_hst.cam_lidar_compare -> reports/cam_lidar/{observations.parquet, summary.json, summary.md}"""
import json
import numpy as np, pandas as pd
from . import match_core as mc, unify_assoc as A
from .calib_k import K, backproject
from .cam_lidar_pair import OUTD
from .cam_lidar_hmr2 import paired_rows

OUT = A.REP / "cam_lidar"; BINS = [0, 3, 5, 8, 12, 16, 100]; LAB = ["<3", "3-5", "5-8", "8-12", "12-16", "16+"]; RMAX = 30.0


def build():
    cal = mc._lidar_cal(); out = []
    for p in sorted(OUTD.glob("rec*/hmr2.parquet")):
        rec = int(p.parent.name[3:]); pm = paired_rows(rec); h = pd.read_parquet(p); cam = pd.read_parquet(A.BULK / f"rec{rec}/camera_people.parquet"); cam["cam_row"] = np.arange(len(cam))
        d = pm.merge(h, on="cam_row", how="inner").merge(cam[["cam_row", "x0", "y0", "x1", "y1", "foot_u", "foot_v", "truncated_bottom", "conf"]], on="cam_row", how="left"); d["recording"] = rec
        x, y, a = mc.pose_at(rec, d.t_ns.values.astype(float)); d["rob_x"], d["rob_y"], d["rob_a"] = x, y, a
        fx_, fy_ = backproject(cal, d.foot_u.values, d.foot_v.values); fx_, fy_ = np.array(fx_).ravel(), np.array(fy_).ravel(); ok = np.isfinite(fx_) & ~d.truncated_bottom.values.astype(bool) & (np.hypot(fx_, fy_) <= RMAX); d["fp_valid"] = ok
        d["fp_rx"], d["fp_ry"] = np.where(ok, fx_, np.nan), np.where(ok, fy_, np.nan)
        k = K["fx"] / d.f_virt.values; X, Y, Z = d.tx.values + d.pel_x.values, d.ty.values + d.pel_y.values, k * d.tz.values + d.pel_z.values; hh, pitch, yaw = cal
        xr = -Y * np.sin(pitch) + Z * np.cos(pitch); yr = -X; d["hmr2_rx"] = np.cos(yaw) * xr - np.sin(yaw) * yr; d["hmr2_ry"] = np.sin(yaw) * xr + np.cos(yaw) * yr; d["hmr2_valid"] = np.isfinite(d.hmr2_rx.values) & (np.hypot(d.hmr2_rx, d.hmr2_ry) <= 60)
        d["range_m"] = np.hypot(d.lid_xr, d.lid_yr); out.append(d)
    d = pd.concat(out, ignore_index=True)
    for m in ("fp", "hmr2"):   # error vector in the robot frame at the camera time: (estimate in robot frame) - (LiDAR in robot frame); lid_xr/yr is already the LiDAR detection in the robot frame at the camera time
        d[f"{m}_fwd"] = d[f"{m}_rx"] - d.lid_xr; d[f"{m}_lat"] = d[f"{m}_ry"] - d.lid_yr; d[f"{m}_err"] = np.hypot(d[f"{m}_fwd"], d[f"{m}_lat"])
    return d


def st(d, m, sel):
    e = d.loc[sel, f"{m}_err"]; f = d.loc[sel, f"{m}_fwd"]; l = d.loc[sel, f"{m}_lat"]
    if len(e) == 0: return dict(n=0)
    return dict(n=int(len(e)), median=float(e.median()), p90=float(e.quantile(0.9)), fwd_median=float(f.median()), lat_median=float(l.median()), fwd_mean=float(f.mean()), lat_mean=float(l.mean()), abs_fwd_median=float(f.abs().median()))


def paired(d, sel, B=1000):
    x = d[sel]; diff = (x.hmr2_err - x.fp_err).values; rec = x.recording.values
    if len(diff) == 0: return {}
    groups = [diff[rec == r] for r in np.unique(rec)]; rng = np.random.default_rng(0); bs = [np.median(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])) for _ in range(B)]
    return dict(n=int(len(diff)), median_diff=float(np.median(diff)), share_hmr2_closer=float((diff < 0).mean()), boot95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], recordings=int(len(groups)))


def loro_offset(d, sel):
    """fwd/lat offsets per method from the other recordings (median of signed error on the common subset), subtracted -> corrected errors."""
    for m in ("fp", "hmr2"):
        d[f"{m}_err_c"] = np.nan
    x = d[sel]
    for r in x.recording.unique():
        tr = x[x.recording != r]; te = x.index[x.recording == r]
        for m in ("fp", "hmr2"):
            of, ol = tr[f"{m}_fwd"].median(), tr[f"{m}_lat"].median(); d.loc[te, f"{m}_err_c"] = np.hypot(d.loc[te, f"{m}_fwd"] - of, d.loc[te, f"{m}_lat"] - ol)
    return d


def main():
    d = build(); d.to_parquet(OUT / "observations.parquet"); common = d.fp_valid & d.hmr2_valid; d = loro_offset(d, common); res = {"recordings": int(d.recording.nunique()), "paired_tracks": int(d.groupby(["recording", "cam_track"]).ngroups), "observations": len(d), "dt_ms_abs_median": float(d.dt_ms.abs().median()), "iou_median": float(d.iou.median()),
                                                                                  "coverage": {"fp_valid": float(d.fp_valid.mean()), "hmr2_valid": float(d.hmr2_valid.mean()), "common": float(common.mean()), "truncated_bottom": float(d.truncated_bottom.mean())}}
    d["bin"] = pd.cut(d.range_m, BINS, labels=LAB, right=False); res["overall"] = {"fp_all_valid": st(d, "fp", d.fp_valid), "hmr2_all_valid": st(d, "hmr2", d.hmr2_valid), "common_fp": st(d, "fp", common), "common_hmr2": st(d, "hmr2", common), "paired_common": paired(d, common)}
    res["by_range"] = {}
    for lab in LAB:
        b = d.bin == lab; res["by_range"][lab] = {"n_obs": int(b.sum()), "coverage_fp": float((d.fp_valid & b).sum() / max(b.sum(), 1)), "coverage_hmr2": float((d.hmr2_valid & b).sum() / max(b.sum(), 1)), "common_fp": st(d, "fp", common & b), "common_hmr2": st(d, "hmr2", common & b), "paired": paired(d, common & b), "fp_all": st(d, "fp", d.fp_valid & b), "hmr2_all": st(d, "hmr2", d.hmr2_valid & b)}
    for thr in (0.5,):   # strict pairs
        s = common & (d.iou >= thr); res[f"strict_iou{thr}"] = {"fp": st(d, "fp", s), "hmr2": st(d, "hmr2", s), "paired": paired(d, s)}
    c = common & np.isfinite(d.fp_err_c) & np.isfinite(d.hmr2_err_c); res["offset_corrected_common"] = {"fp": dict(median=float(d.fp_err_c[c].median()), p90=float(d.fp_err_c[c].quantile(.9))), "hmr2": dict(median=float(d.hmr2_err_c[c].median()), p90=float(d.hmr2_err_c[c].quantile(.9)))}
    res["offset_corrected_by_range"] = {lab: {m: dict(median=float(d[f"{m}_err_c"][c & (d.bin == lab)].median()), p90=float(d[f"{m}_err_c"][c & (d.bin == lab)].quantile(.9))) for m in ("fp", "hmr2")} for lab in LAB if (c & (d.bin == lab)).any()}
    (OUT / "summary.json").write_text(json.dumps(res, indent=1))
    L = [f"{res['recordings']} recordings, {res['paired_tracks']} paired camera tracks, {res['observations']} paired observations; median |dt| {res['dt_ms_abs_median']:.1f} ms, median pairing IoU {res['iou_median']:.2f}", f"coverage of paired observations: foot point valid {res['coverage']['fp_valid']:.1%} (cut-off box bottoms {res['coverage']['truncated_bottom']:.1%}), HMR2 {res['coverage']['hmr2_valid']:.1%}, common {res['coverage']['common']:.1%}", "",
         "| LiDAR range m | obs | coverage fp / HMR2 | common n | fp median / p90 | HMR2 median / p90 | fp fwd / lat bias | HMR2 fwd / lat bias | HMR2 closer (share, boot 95% of median diff) |", "|---|---|---|---|---|---|---|---|---|"]
    def row(name, b):
        f, h, p = b["common_fp"], b["common_hmr2"], b["paired"]
        if f["n"] == 0: return
        L.append(f"| {name} | {b['n_obs']} | {b['coverage_fp']:.0%} / {b['coverage_hmr2']:.0%} | {f['n']} | {f['median']:.2f} / {f['p90']:.2f} | {h['median']:.2f} / {h['p90']:.2f} | {f['fwd_median']:+.2f} / {f['lat_median']:+.2f} | {h['fwd_median']:+.2f} / {h['lat_median']:+.2f} | {p['share_hmr2_closer']:.0%} ({p['median_diff']:+.2f} [{p['boot95'][0]:+.2f}, {p['boot95'][1]:+.2f}]) |")
    for lab in LAB: row(lab, res["by_range"][lab])
    o = res["overall"]; row("all", {"n_obs": res["observations"], "coverage_fp": res["coverage"]["fp_valid"], "coverage_hmr2": res["coverage"]["hmr2_valid"], "common_fp": o["common_fp"], "common_hmr2": o["common_hmr2"], "paired": o["paired_common"]})
    L += ["", f"each method on all of its own valid observations: fp n={o['fp_all_valid']['n']} median {o['fp_all_valid']['median']:.2f} p90 {o['fp_all_valid']['p90']:.2f}; HMR2 n={o['hmr2_all_valid']['n']} median {o['hmr2_all_valid']['median']:.2f} p90 {o['hmr2_all_valid']['p90']:.2f}",
          f"strict pairs (IoU >= 0.5): fp {res['strict_iou0.5']['fp']['median']:.2f}/{res['strict_iou0.5']['fp']['p90']:.2f}, HMR2 {res['strict_iou0.5']['hmr2']['median']:.2f}/{res['strict_iou0.5']['hmr2']['p90']:.2f} (n={res['strict_iou0.5']['fp']['n']})",
          f"leave-one-recording-out constant offset removed (common subset): fp {res['offset_corrected_common']['fp']['median']:.2f}/{res['offset_corrected_common']['fp']['p90']:.2f}, HMR2 {res['offset_corrected_common']['hmr2']['median']:.2f}/{res['offset_corrected_common']['hmr2']['p90']:.2f}"]
    (OUT / "summary.md").write_text("\n".join(L)); print("\n".join(L))


if __name__ == "__main__": main()
