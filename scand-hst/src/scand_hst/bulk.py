"""Bulk extraction for SCAND Spot bags: camera person tracks + skeleton/head/body cues, and Velodyne person-like clusters.

One pass per bag over /image_raw/compressed (every STRIDE-th frame), /velodyne_points (every scan), /odom, /tf.
Outputs (datasets/scand_stars_aligned/v1_bulk/rec<N>/, resumable; meta.json is written last):
  camera_people.parquet  per (frame, track): box, foot pixel, truncation flag, ground-plane position in the robot frame
                         (rx, ry; calib_k, ESTIMATED extrinsics, provided intrinsics) and odom frame (ox, oy), pose/cue flags
  camera_pose.npz        row-aligned BlazePose kp2d/kp3d/vis + head_yaw/body_yaw (camera horizontal plane) + face_score
  lidar_clusters.parquet per scan person-like cluster (base_link frame + odom frame, height, extent, points, track_id)
  odom.npz               odom (t_ns, x, y, yaw)
Heuristics, not labels: camera tracks are YOLO+ByteTrack; lidar clusters are ground-removed Euclidean clusters filtered by
size, then tracked with nearest-neighbour matching; neither is verified as a person. base_link is ASSUMED to coincide with
the odom `body` origin (no base_link<->body TF recorded). No gaze is estimated.
Usage: python -m scand_hst.bulk --recording 67 [--gpu 0] [--stride 3] [--max-seconds 30]
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import minimum_filter
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .bag_inventory import BAG_DIR, recording_number
from .calib_k import backproject

WS = Path(__file__).resolve().parents[3]
OUT = WS / "datasets" / "scand_stars_aligned" / "v1_bulk"
DETECTOR = Path("/home/nail/Documents/TRAN2026/ultralytics/yolo12m.pt")
CAL = json.loads((WS / "scand-hst" / "reports" / "camera_calibration_known_K.json").read_text())
CALP = (CAL["params"]["camera_height_m"], CAL["params"]["pitch_down_rad"], CAL["params"]["yaw_rad"])
STRIDE = 3
MIN_POSE_BOX_H = 80
IMG_W, IMG_H = 1280, 720
EDGE = 4
MAX_RANGE_M = 25.0
VELO_Z = 0.86  # base_link->velodyne (recorded in /tf), identity rotation


def quat_yaw(q):
    return float(np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))


# ---------------------------------------------------------------- lidar
def parse_cloud(m):
    n = m.width * m.height
    buf = np.frombuffer(bytes(m.data), np.uint8).reshape(n, m.point_step)
    f = {x.name: x.offset for x in m.fields}
    g = lambda k: np.ascontiguousarray(buf[:, f[k]:f[k] + 4]).view(np.float32).ravel()
    return np.stack([g("x"), g("y"), g("z")], 1)


def cluster_scan(p):
    """Person-like clusters of one scan (velodyne frame, x fwd, y left, z up). Returns list of dicts."""
    p = p[np.isfinite(p).all(1)]
    r = np.hypot(p[:, 0], p[:, 1])
    p = p[(r > 0.8) & (r < 20.0)]
    if len(p) < 50:
        return []
    G, cell = 80, 0.5
    ix = np.clip(((p[:, 0] + 20) / cell).astype(int), 0, G - 1)
    iy = np.clip(((p[:, 1] + 20) / cell).astype(int), 0, G - 1)
    gmin = np.full((G, G), np.inf)
    np.minimum.at(gmin, (ix, iy), p[:, 2])
    gmin = minimum_filter(gmin, size=3, mode="nearest")
    finite = np.isfinite(gmin)
    gmin[~finite] = np.percentile(p[:, 2], 2)
    h = p[:, 2] - gmin[ix, iy]
    keep = (h > 0.25) & (h < 2.3)
    q, hq = p[keep], h[keep]
    if len(q) < 20:
        return []
    vox = np.floor(q / 0.08).astype(np.int64)
    _, u = np.unique(vox, axis=0, return_index=True)
    q, hq = q[u], hq[u]
    pairs = cKDTree(q[:, :2]).query_pairs(0.3, output_type="ndarray")
    n = len(q)
    if len(pairs) == 0:
        return []
    A = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, lab = connected_components(A, directed=False)
    out = []
    for c in np.unique(lab):
        idx = np.where(lab == c)[0]
        if len(idx) < 8:
            continue
        pc, hc = q[idx], hq[idx]
        ext = pc[:, :2].max(0) - pc[:, :2].min(0)
        top, low = float(hc.max()), float(hc.min())
        if not (0.9 <= top <= 2.2 and low < 0.7 and 0.15 <= ext.max() <= 1.3):
            continue
        cx, cy = pc[:, :2].mean(0)
        out.append({"cx": float(cx), "cy": float(cy), "top_h": top, "ext_x": float(ext[0]), "ext_y": float(ext[1]), "n_pts": int(len(idx))})
    return out


def track_clusters(rows, t_ns, max_gap=5, gate=0.8):
    """Nearest-neighbour tracking in the odom frame (rows: per scan lists of (ox, oy)). Returns track ids per row."""
    ids = [[] for _ in rows]
    tracks, nxt = {}, 0  # id -> dict(pos, vel, last)
    for s, r in enumerate(rows):
        if r:
            P = np.array([[c[0], c[1]] for c in r])
            tids = list(tracks)
            assigned = {}
            if tids:
                dt = np.array([(t_ns[s] - tracks[i]["t"]) / 1e9 for i in tids])
                pred = np.array([tracks[i]["pos"] + tracks[i]["vel"] * d for i, d in zip(tids, dt)])
                C = np.hypot(*(pred[:, None, :] - P[None]).transpose(2, 0, 1))
                ri, ci = linear_sum_assignment(C)
                for a, b in zip(ri, ci):
                    if C[a, b] < gate:
                        assigned[b] = tids[a]
            for j in range(len(r)):
                if j in assigned:
                    i = assigned[j]
                    dt = max((t_ns[s] - tracks[i]["t"]) / 1e9, 1e-3)
                    v = (P[j] - tracks[i]["pos"]) / dt
                    tracks[i].update(vel=0.6 * tracks[i]["vel"] + 0.4 * v, pos=P[j], t=t_ns[s], s=s)
                else:
                    i, nxt = nxt, nxt + 1
                    tracks[i] = {"pos": P[j], "vel": np.zeros(2), "t": t_ns[s], "s": s}
                ids[s].append(i)
        for i in [i for i, t in tracks.items() if s - t["s"] > max_gap]:
            del tracks[i]
    return ids


# ---------------------------------------------------------------- camera
def run_bag(rec, gpu=0, stride=STRIDE, max_seconds=None, out_root=OUT):
    import cv2
    from rosbags.highlevel import AnyReader
    from ultralytics import YOLO

    from .extract_pose import extract, make_landmarker

    out = Path(out_root) / f"rec{rec}"
    if (out / "meta.json").exists():
        return json.loads((out / "meta.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    bag = next(p for p in BAG_DIR.glob("*.bag") if recording_number(p) == rec)
    t_start = time.time()
    model = YOLO(str(DETECTOR))
    lm, mp = make_landmarker()
    rows, poses = [], []
    odom, scans = [], []  # odom (t,x,y,yaw); scans (t, clusters)
    n_img = n_proc = 0
    with AnyReader([bag]) as r:
        want = {"/image_raw/compressed", "/velodyne_points", "/odom"}
        conns = [c for c in r.connections if c.topic in want]
        has_img = any(c.topic == "/image_raw/compressed" for c in conns)
        t0 = r.start_time
        stop = None if max_seconds is None else int(t0 + max_seconds * 1e9)
        for c, t, raw in r.messages(connections=conns, stop=stop):
            if c.topic == "/odom":
                m = r.deserialize(raw, c.msgtype)
                po = m.pose.pose
                odom.append((int(t), po.position.x, po.position.y, quat_yaw(po.orientation)))
            elif c.topic == "/velodyne_points":
                scans.append((int(t), cluster_scan(parse_cloud(r.deserialize(raw, c.msgtype)))))
            else:
                n_img += 1
                if (n_img - 1) % stride:
                    continue
                n_proc += 1
                m = r.deserialize(raw, c.msgtype)
                img = cv2.imdecode(np.frombuffer(bytes(m.data), np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                res = model.track(img, persist=True, tracker="bytetrack.yaml", classes=[0], conf=0.25, verbose=False, device=gpu)[0]
                b = res.boxes
                ids = b.id.int().cpu().numpy() if b.id is not None else np.full(len(b), -1)
                for i, bx, cf in zip(ids, b.xyxy.cpu().numpy(), b.conf.cpu().numpy()):
                    row = {"frame": n_proc - 1, "img_msg": n_img - 1, "t_ns": int(t), "track": int(i), "conf": float(cf),
                           "x0": float(bx[0]), "y0": float(bx[1]), "x1": float(bx[2]), "y1": float(bx[3])}
                    if bx[3] - bx[1] >= MIN_POSE_BOX_H:
                        e = extract(lm, mp, img, bx)
                    else:
                        e = None
                    rows.append(row)
                    poses.append(e)
    odom = np.array(odom, dtype=np.float64)
    ot = odom[:, 0] if len(odom) else np.zeros(0)

    def pose_at(t):
        return (np.interp(t, ot, odom[:, 1]), np.interp(t, ot, odom[:, 2]), np.interp(t, ot, np.unwrap(odom[:, 3])))

    df = pd.DataFrame(rows)
    n = len(df)
    nan = np.nan
    kp2d, kp3d, vis = np.full((n, 33, 2), nan, np.float32), np.full((n, 33, 3), nan, np.float32), np.zeros((n, 33), np.float32)
    flags = {k: np.zeros(n, bool) for k in ("pose_detected", "head_valid", "head_ear_only_valid", "face_visible", "body_valid")}
    num = {k: np.full(n, nan, np.float32) for k in ("head_yaw_camera", "body_yaw_camera", "face_score")}
    for i, e in enumerate(poses):
        if e is None:
            continue
        flags["pose_detected"][i] = e["detected"]
        if e["detected"]:
            kp2d[i], kp3d[i], vis[i] = e["kp2d"], e["kp3d"], e["vis"]
            num["face_score"][i] = e["face_score"]
            flags["head_ear_only_valid"][i] = e["head_ear_only_valid"]
            flags["face_visible"][i] = e["face_visible"]
            flags["head_valid"][i] = e["head_valid"]
            flags["body_valid"][i] = e["body_valid"]
            if e["head_valid"]:
                num["head_yaw_camera"][i] = e["head_yaw"]
            if e["body_valid"]:
                num["body_yaw_camera"][i] = e["body_yaw"]
    if n:
        df["foot_u"], df["foot_v"] = (df.x0 + df.x1) / 2, df.y1
        df["truncated_bottom"] = df.y1 >= IMG_H - EDGE
        df["truncated_side"] = (df.x0 <= EDGE) | (df.x1 >= IMG_W - EDGE)
        rx, ry = backproject(CALP, df.foot_u.values, df.foot_v.values)
        ok = np.isfinite(rx) & (rx > 0) & (rx < MAX_RANGE_M) & ~df.truncated_bottom.values
        df["position_valid"] = ok
        df["rx"], df["ry"] = np.where(ok, rx, nan), np.where(ok, ry, nan)
        px, py, pyaw = zip(*[pose_at(t) for t in df.t_ns.values])
        px, py, pyaw = map(np.array, (px, py, pyaw))
        df["ox"] = px + np.cos(pyaw) * df.rx - np.sin(pyaw) * df.ry
        df["oy"] = py + np.sin(pyaw) * df.rx + np.cos(pyaw) * df.ry
        for k, v in {**flags, **num}.items():
            df[k] = v
    df.to_parquet(out / "camera_people.parquet", index=False)
    np.savez_compressed(out / "camera_pose.npz", kp2d=kp2d, kp3d=kp3d, vis=vis)

    # lidar: velodyne frame == base_link shifted up VELO_Z, same axes
    lrows = []
    ts = np.array([s[0] for s in scans], np.int64)
    per_scan = []
    for t, cl in scans:
        px, py, pyaw = pose_at(t)
        per_scan.append([(px + np.cos(pyaw) * c["cx"] - np.sin(pyaw) * c["cy"], py + np.sin(pyaw) * c["cx"] + np.cos(pyaw) * c["cy"]) for c in cl])
    tids = track_clusters(per_scan, ts) if scans else []
    for s, ((t, cl), ps, ti) in enumerate(zip(scans, per_scan, tids)):
        for c, (ox, oy), k in zip(cl, ps, ti):
            lrows.append({"scan": s, "t_ns": int(t), "track": int(k), "bx": c["cx"], "by": c["cy"], "ox": float(ox), "oy": float(oy),
                          "top_h": c["top_h"], "ext_x": c["ext_x"], "ext_y": c["ext_y"], "n_pts": c["n_pts"]})
    pd.DataFrame(lrows).to_parquet(out / "lidar_clusters.parquet", index=False)
    np.savez_compressed(out / "odom.npz", odom=odom)
    meta = {"recording": rec, "bag": bag.name, "stride": stride, "max_seconds": max_seconds, "image_msgs_read": n_img,
            "frames_processed": n_proc, "has_front_camera": has_img, "camera_rows": int(n),
            "camera_tracks": int(df.track.nunique()) if n else 0, "pose_rows": int(flags["pose_detected"].sum()),
            "head_valid_rows": int(flags["head_valid"].sum()), "body_valid_rows": int(flags["body_valid"].sum()),
            "position_valid_rows": int(df.position_valid.sum()) if n else 0,
            "lidar_scans": len(scans), "lidar_clusters": len(lrows),
            "lidar_tracks": len({r["track"] for r in lrows}), "odom_msgs": int(len(odom)),
            "calibration": "camera_calibration_known_K.json (provided K; extrinsics estimated)",
            "gaze": "not estimated", "wall_s": round(time.time() - t_start, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--recording", type=int, required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--stride", type=int, default=STRIDE)
    ap.add_argument("--max-seconds", type=float)
    ap.add_argument("--out-root")
    a = ap.parse_args()
    print(json.dumps(run_bag(a.recording, a.gpu, a.stride, a.max_seconds, a.out_root or OUT), indent=1))
