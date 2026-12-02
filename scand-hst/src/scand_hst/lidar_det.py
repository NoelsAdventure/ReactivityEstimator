"""Learned lidar pedestrian detection on SCAND Velodyne scans, then odom-frame tracking.

Model: VoxelNeXt (nuScenes, OpenPCDet weights via torch-pointcloud 0.0.18; mAP 61.2 on nuScenes). This is NOT CenterPoint:
the CenterPoint checkpoints are not in the released package. It is a fully sparse, center-based detector.
Domain gap (not validated on SCAND): nuScenes is 32-beam at ~1.84 m, SCAND is a 16-beam Velodyne Puck at 0.86 m above
base_link on a Spot. Input follows the nuScenes convention: sensor frame x right / y forward / z up, raw reflectance,
10 sweeps accumulated into the current scan (odometry-compensated, planar), per-point time lag in seconds.
Velodyne frame (x fwd, y left): x_ns = -y_v, y_ns = x_v; ground is shifted to z=-1.84 m (nuScenes sensor height).
Outputs per bag: lidar_det.parquet (pedestrian boxes, score>=SCORE_MIN, velodyne + odom frame, track id).
Usage: python -m scand_hst.lidar_det --recording 67 [--gpu 0] [--stride 1] [--max-seconds 30] [--out-root DIR]
"""

import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .bag_inventory import BAG_DIR, recording_number
from .bulk import OUT, VELO_Z, parse_cloud, quat_yaw, track_clusters

MODEL = "voxelnext.nuscenes.openpcdet"
SWEEPS = 10
NS_SENSOR_HEIGHT = 1.84
SCORE_MIN = 0.1
NMS_IOU = 0.2
PED = 8  # nuScenes class index of 'pedestrian'


def load_model(device):
    from torch_pointcloud.models import create_model, model_info

    model = create_model(MODEL, task="detection", pretrained=True).to(device).eval()
    return model, model_info(MODEL, task="detection")["transform"]


def raw_cloud(m):
    """xyz + intensity (float32) from a PointCloud2."""
    n = m.width * m.height
    buf = np.frombuffer(bytes(m.data), np.uint8).reshape(n, m.point_step)
    f = {x.name: x.offset for x in m.fields}
    g = lambda k: np.ascontiguousarray(buf[:, f[k]:f[k] + 4]).view(np.float32).ravel()
    a = np.stack([g("x"), g("y"), g("z"), g("intensity")], 1)
    return a[np.isfinite(a).all(1)]


def to_current(pts, pose_then, pose_now):
    """Planar rigid transform of base-frame points from the sweep pose to the current pose (poses = x, y, yaw in odom)."""
    x0, y0, a0 = pose_then
    x1, y1, a1 = pose_now
    c0, s0, c1, s1 = np.cos(a0), np.sin(a0), np.cos(a1), np.sin(a1)
    ox = x0 + c0 * pts[:, 0] - s0 * pts[:, 1]
    oy = y0 + s0 * pts[:, 0] + c0 * pts[:, 1]
    dx, dy = ox - x1, oy - y1
    out = pts.copy()
    out[:, 0], out[:, 1] = c1 * dx + s1 * dy, -s1 * dx + c1 * dy
    return out


@torch.no_grad()
def detect(model, transform, sweep_pts, dt, ground_z, device):
    """sweep_pts: (N, 4) velodyne-frame x,y,z,intensity (already in current frame); dt (N,) seconds."""
    xyz = np.stack([-sweep_pts[:, 1], sweep_pts[:, 0], sweep_pts[:, 2] - ground_z - NS_SENSOR_HEIGHT], 1)
    data = {"pos": torch.from_numpy(xyz.astype(np.float32)), "intensity": torch.from_numpy(sweep_pts[:, 3:4].astype(np.float32)),
            "timestamp": torch.from_numpy(dt[:, None].astype(np.float32))}
    data = transform(data)
    g = lambda k: data[k].to(device)
    out = model(g("voxel"), g("pos_voxel"), g("voxel_num_points"), torch.zeros(len(data["pos_voxel"]), dtype=torch.long, device=device))
    det = model.decode(out)
    keep = (det["scores"] > SCORE_MIN) & (det["labels"] == PED)
    if not keep.any():
        return np.zeros((0, 7), np.float32), np.zeros(0), np.zeros((0, 2))
    from torch_pointcloud.ops.box3d import nms3d

    b, s, v = det["boxes"][keep], det["scores"][keep], det["velocity"][keep]
    idx = nms3d(b, s, NMS_IOU)
    return b[idx].cpu().numpy(), s[idx].cpu().numpy(), v[idx].cpu().numpy()


def run_bag(rec, gpu=0, stride=1, max_seconds=None, out_root=OUT):
    from rosbags.highlevel import AnyReader

    out = Path(out_root) / f"rec{rec}"
    if (out / "lidar_det_meta.json").exists():
        return json.loads((out / "lidar_det_meta.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    device = f"cuda:{gpu}"
    model, transform = load_model(device)
    bag = next(p for p in BAG_DIR.glob("*.bag") if recording_number(p) == rec)
    t_start = time.time()
    odom = []
    with AnyReader([bag]) as r:  # odom first (cheap), needed for sweep accumulation
        for c, t, raw in r.messages(connections=[c for c in r.connections if c.topic == "/odom"]):
            po = r.deserialize(raw, c.msgtype).pose.pose
            odom.append((int(t), po.position.x, po.position.y, quat_yaw(po.orientation)))
    odom = np.array(odom, np.float64)
    ot, oyaw = odom[:, 0], np.unwrap(odom[:, 3])
    pose_at = lambda t: (np.interp(t, ot, odom[:, 1]), np.interp(t, ot, odom[:, 2]), np.interp(t, ot, oyaw))
    rows, hist, nscan, ground_zs = [], deque(maxlen=SWEEPS), 0, []
    with AnyReader([bag]) as r:
        conns = [c for c in r.connections if c.topic == "/velodyne_points"]
        stop = None if max_seconds is None else int(r.start_time + max_seconds * 1e9)
        for c, t, raw in r.messages(connections=conns, stop=stop):
            pts = raw_cloud(r.deserialize(raw, c.msgtype))
            pts = pts[(np.hypot(pts[:, 0], pts[:, 1]) > 0.8)]
            hist.append((int(t), pts, pose_at(int(t))))
            nscan += 1
            if (nscan - 1) % stride:
                continue
            now = hist[-1]
            # one ground height per recording-time window: 2nd percentile of z within 12 m (flat-ground assumption, Spot is low)
            near = now[1][np.hypot(now[1][:, 0], now[1][:, 1]) < 12]
            if len(near):
                ground_zs.append(np.percentile(near[:, 2], 2))
            gz = float(np.median(ground_zs[-100:])) if ground_zs else -VELO_Z - 0.4
            P, D = [], []
            for tt, p, pose in hist:
                P.append(to_current(p[:, :2], pose, now[2]) if False else np.c_[to_current(np.c_[p[:, :2]], pose, now[2]), p[:, 2:]])
                D.append(np.full(len(p), (now[0] - tt) / 1e9, np.float32))
            P, D = np.concatenate(P), np.concatenate(D)
            boxes, scores, vel = detect(model, transform, P, D, gz, device)
            px, py, pyaw = now[2]
            for b, sc, v in zip(boxes, scores, vel):
                bx, by = b[1], -b[0]  # velodyne frame
                ox = px + np.cos(pyaw) * bx - np.sin(pyaw) * by
                oy = py + np.sin(pyaw) * bx + np.cos(pyaw) * by
                rows.append({"scan": nscan - 1, "t_ns": now[0], "score": float(sc), "bx": float(bx), "by": float(by), "bz_ns": float(b[2]),
                             "dx": float(b[3]), "dy": float(b[4]), "dz": float(b[5]), "yaw_v": float(b[6] - np.pi / 2),
                             "vx_v": float(v[1]), "vy_v": float(-v[0]), "ox": float(ox), "oy": float(oy)})
    df = pd.DataFrame(rows)
    if len(df):
        ts = np.array(sorted(df.t_ns.unique()), np.int64)
        per = [[(r.ox, r.oy) for r in df[df.t_ns == t].itertuples()] for t in ts]
        ids = track_clusters(per, ts, max_gap=3, gate=1.0)
        order = {t: i for i, t in enumerate(ts)}
        counters = {i: 0 for i in range(len(ts))}
        tr = []
        for r in df.itertuples():
            i = order[r.t_ns]
            tr.append(ids[i][counters[i]])
            counters[i] += 1
        df["track"] = tr
    df.to_parquet(out / "lidar_det.parquet", index=False)
    meta = {"recording": rec, "model": MODEL, "scans": nscan, "stride": stride, "detections": int(len(df)),
            "tracks": int(df.track.nunique()) if len(df) else 0, "score_min": SCORE_MIN, "sweeps": SWEEPS,
            "ground_z_median": float(np.median(ground_zs)) if ground_zs else None, "wall_s": round(time.time() - t_start, 1)}
    (out / "lidar_det_meta.json").write_text(json.dumps(meta, indent=1))
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--recording", type=int, required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--max-seconds", type=float)
    ap.add_argument("--out-root")
    a = ap.parse_args()
    print(json.dumps(run_bag(a.recording, a.gpu, a.stride, a.max_seconds, a.out_root or OUT), indent=1))
