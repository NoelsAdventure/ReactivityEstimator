"""Construction pairing (the JRMOT idea): pair each camera box with the LiDAR points inside its own viewing cone, instead of comparing camera tracks with LiDAR tracks afterwards.
For every survey person with a box-confirmed camera track (stage2b/sns_box_link.csv, column `truth`) and every one of the clip's 10 raw steps with a camera observation (<= 60 ms): take the Velodyne scan nearest in time,
keep the points inside the horizontal cone spanned by the box's left and right edges (seen from the camera position, with the refit calibration), remove the ground (grid minimum), cluster what is left along the ground
plane and keep the person-sized cluster (relaxed size rules so partly seen people still count). The cluster centroid (robot frame) is a LiDAR-MEASURED position of that camera person at that step; there is no detector and no track-level linking.
Output: datasets/scand_stars_aligned/v1_stage2f/cone_pairs.parquet (one row per person and step: found, x, y, range, n_pts, top height, extent, foot-point x, y).
Usage: python -m scand_hst.cone_pair [--recordings 33 101 ...]"""
import argparse
import numpy as np, pandas as pd
from scipy.ndimage import minimum_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from rosbags.highlevel import AnyReader
from . import match_core as mc
from . import unify_assoc as A
from .bulk import parse_cloud
from .calib_k import K, backproject
from .unify_render import BAG_DIR
from .bag_inventory import recording_number

WS = A.REP.parents[1]; B = WS / "datasets/scand_stars_aligned"; DT_MAX = 0.06; MARGIN_DEG = 1.5


def cone_bounds(cal, x0, x1, ymid):
    """Azimuths (robot frame, left positive) of the box's left and right edges, from the pixel columns x0 and x1 at row ymid. Same geometry as calib_k.backproject (azimuth = atan2(dy, dx) + yaw) but without intersecting the ground,
    so it also works for boxes whose mid row is above the horizon (nearby people)."""
    h, pitch, yaw = cal[0], cal[1], cal[2]; b = (float(ymid) - K["cy"]) / K["fy"]; az = []
    for u in (x0, x1):
        a = (float(u) - K["cx"]) / K["fx"]; az.append(float(np.arctan2(-a, np.cos(pitch) - b * np.sin(pitch)) + yaw))
    return min(az), max(az)


def ground_height(p):
    G, cell = 80, 0.5
    ix = np.clip(((p[:, 0] + 20) / cell).astype(int), 0, G - 1); iy = np.clip(((p[:, 1] + 20) / cell).astype(int), 0, G - 1)
    gmin = np.full((G, G), np.inf); np.minimum.at(gmin, (ix, iy), p[:, 2]); gmin = minimum_filter(gmin, size=3, mode="nearest"); gmin[~np.isfinite(gmin)] = np.percentile(p[:, 2], 2)
    return p[:, 2] - gmin[ix, iy]


def cone_cluster(p, h, cam_xy, lo, hi, foot_range):
    """Person-sized cluster inside the cone [lo, hi] (azimuth from the camera); returns dict or None. Relaxed rules: at least 5 points, top 0.6-2.3 m above ground, horizontal extent <= 1.5 m."""
    d = p[:, :2] - cam_xy; az = np.arctan2(d[:, 1], d[:, 0]); rng = np.hypot(d[:, 0], d[:, 1]); m = (az >= lo - np.deg2rad(MARGIN_DEG)) & (az <= hi + np.deg2rad(MARGIN_DEG)) & (rng > 0.8) & (rng < 20.0) & (h > 0.25) & (h < 2.3)
    q, hq = p[m], h[m]; npts = int(len(q))
    if len(q) < 5: return {"n_cone_pts": npts, "found": False}
    vox = np.floor(q / 0.08).astype(np.int64); _, u = np.unique(vox, axis=0, return_index=True); q, hq = q[u], hq[u]
    if len(q) < 5: return {"n_cone_pts": npts, "found": False}
    pairs = cKDTree(q[:, :2]).query_pairs(0.3, output_type="ndarray")
    if len(pairs) == 0: return {"n_cone_pts": npts, "found": False}
    n = len(q); _, lab = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)), directed=False); best = None
    for c in np.unique(lab):
        idx = np.where(lab == c)[0]
        if len(idx) < 5: continue
        pc, hc = q[idx], hq[idx]; ext = pc[:, :2].max(0) - pc[:, :2].min(0); top = float(hc.max())
        if not (0.6 <= top <= 2.3 and ext.max() <= 1.5): continue
        cx, cy = pc[:, :2].mean(0); r = float(np.hypot(cx - cam_xy[0], cy - cam_xy[1])); score = len(idx) - 4.0 * abs(r - foot_range) / max(foot_range, 1.0)
        if best is None or score > best[0]: best = (score, {"x": float(cx), "y": float(cy), "range": r, "n_pts": int(len(idx)), "top_h": top, "ext": float(ext.max()), "n_cone_pts": npts, "found": True})
    return best[1] if best else {"n_cone_pts": npts, "found": False}


def run_clip(rec, clip, people, cal, cam, bag_ns):
    """people: rows with person, truth (camera track). Returns list of dict rows."""
    rows = []; steps = []
    for q in people.itertuples():
        tr = cam[cam.track == int(q.truth)].sort_values("t_ns")
        if len(tr) == 0: continue
        for s, t in enumerate(bag_ns):
            j = int(np.argmin(np.abs(tr.t_ns.values - t)))
            if abs(tr.t_ns.values[j] - t) <= DT_MAX * 1e9: steps.append((q, s, int(t), tr.iloc[j]))
    if not steps: return rows
    wanted = sorted({t for _, _, t, _ in steps}); scans = {}
    bag = next(p for p in BAG_DIR.glob("*.bag") if recording_number(p) == rec)
    with AnyReader([bag]) as r:
        conns = [c for c in r.connections if c.topic == "/velodyne_points"]
        for t in wanted:
            best = None
            for c, tt, raw in r.messages(connections=conns, start=t - 80_000_000, stop=t + 80_000_000):
                if best is None or abs(tt - t) < abs(best[0] - t): best = (tt, raw, c)
            if best is not None:
                m = r.deserialize(best[1], best[2].msgtype); p = parse_cloud(m); p = p[np.isfinite(p).all(1)]; scans[t] = (p, ground_height(p), (best[0] - t) / 1e9)
    for q, s, t, o in steps:
        if t not in scans: continue
        p, h, dts = scans[t]; lo, hi = cone_bounds(cal, o.x0, o.x1, (o.y0 + o.y1) / 2); fx, fy = np.array(backproject(mc._lidar_cal(), np.array([o.foot_u]), np.array([o.foot_v]))).ravel() if not o.truncated_bottom else (np.nan, np.nan)
        foot_range = float(np.hypot(fx - cal[3], fy - cal[4])) if np.isfinite(fx) else 6.0
        res = cone_cluster(p, h, np.array([cal[3], cal[4]]), lo, hi, foot_range)
        rows.append({"clip": clip, "person": int(q.person), "recording": rec, "step": s, "t_ns": t, "foot_range": foot_range, "foot_x": float(fx), "foot_y": float(fy), "scan_dt_s": dts, **(res or {"found": False, "n_cone_pts": 0})})
    return rows


def main(recs=None):
    nat = pd.read_csv(B / "v1_stage2/stage2a/sns_native_all/people.csv"); lk = pd.read_csv(B / "v1_stage2b/stage2b/sns_box_link.csv")[["clip", "person", "truth"]]
    nat["person"] = nat.person.astype(int); lk["person"] = lk.person.astype(int); m = nat.merge(lk, on=["clip", "person"], how="inner"); cal = A.calibration_refit(); out = []
    for rec, g in m.groupby("recording"):
        if recs and rec not in recs: continue
        cam = pd.read_parquet(mc.BULK / f"rec{rec}/camera_people.parquet")
        for clip, gc in g.groupby("clip"):
            rw = pd.read_parquet(B / f"v0_pilot/sns_all/rows/{clip}.parquet"); bag_ns = np.sort(rw.bag_ns.unique()).astype(np.int64)
            if len(bag_ns) != 10: continue
            out += run_clip(rec, clip, gc, cal, cam, bag_ns)
        print("recording", rec, "rows so far", len(out), flush=True)
    df = pd.DataFrame(out); df.to_parquet(B / "v1_stage2f/cone_pairs.parquet")
    print("person-steps with a camera observation:", len(df), "| with a person-sized LiDAR cluster in the cone:", int(df.found.sum()), f"({df.found.mean():.0%})")
    per = df.groupby(["clip", "person"]).found.sum(); print("people:", len(per), "| with >= 5 cone steps:", int((per >= 5).sum()), "| >= 3:", int((per >= 3).sum()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--recordings", type=int, nargs="*"); main(set(ap.parse_args().recordings or []) or None)
