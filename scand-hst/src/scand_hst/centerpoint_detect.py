"""CenterPoint-PointPillar (OpenPCDet nuScenes zoo: cbgs_dyn_pp_centerpoint, mAP 50.03 / NDS 60.70; checkpoint centerpoint_pointpillar_dyn_nuscenes_openpcdet.pth, loaded with torch weights_only=True) on SCAND Velodyne scans.
Runs in ~/venvs/lidardets with the (patched) coda-models pcdet code, which has CenterPoint, DynPillarVFE and CenterHead; config files are copied from OpenPCDet master (cfgs/centerpoint_master/). torch_scatter is replaced by a pure-torch shim (~/lidar_work/shims).
Input = EXACTLY VoxelNeXt's recipe (lidar_det.py): 10 odometry-compensated sweeps, points closer than 0.8 m dropped, nuScenes frame (x = -y_v, y = x_v, z = z_v - ground_z - 1.84), raw reflectance, per-point time lag in seconds.
Output: parquet (clip, t_ns, scan, cls, score, bx, by (Velodyne frame), bz, l, w, h, yaw_v) for all 10 nuScenes classes at score >= 0.1; windows start 1.2 s earlier than listed (sweep history) but only scans inside the listed window are written.
Usage: python -m scand_hst.centerpoint_detect REC T0 T1 OUT.parquet [--windows JSON] [--gpu 0]"""
from scand_hst import paths as _P  # noqa: E402
import argparse, os, sys, time, json
from collections import deque
from pathlib import Path
import numpy as np, pandas as pd

CODA = Path.home() / "lidar_work/coda-models"; CKPT = Path.home() / "lidar_work/ckpts/centerpoint_pointpillar_dyn_nuscenes_openpcdet.pth"; CFG = "cfgs/centerpoint_master/cbgs_dyn_pp_centerpoint.yaml"
BAG_DIR = (_P.DATA / "scand"); SWEEPS = 10; NS_SENSOR_HEIGHT = 1.84; HIST_NS = 1_200_000_000


def find_bag(rec):
    for p in BAG_DIR.rglob("*.bag"):
        if p.stem.rsplit("_", 1)[-1] == str(rec): return p
    raise FileNotFoundError(rec)


def cloud(m):
    n = m.width * m.height; buf = np.frombuffer(bytes(m.data), np.uint8).reshape(n, m.point_step); f = {x.name: x.offset for x in m.fields}
    g = lambda k: np.ascontiguousarray(buf[:, f[k]:f[k] + 4]).view(np.float32).ravel(); a = np.stack([g("x"), g("y"), g("z"), g("intensity")], 1); return a[np.isfinite(a).all(1)]


def quat_yaw(q): return float(np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2)))


def to_current(p, pose_then, pose_now):
    x0, y0, a0 = pose_then; x1, y1, a1 = pose_now; c0, s0, c1, s1 = np.cos(a0), np.sin(a0), np.cos(a1), np.sin(a1)
    ox = x0 + c0 * p[:, 0] - s0 * p[:, 1]; oy = y0 + s0 * p[:, 0] + c0 * p[:, 1]; dx, dy = ox - x1, oy - y1; return np.stack([c1 * dx + s1 * dy, -s1 * dx + c1 * dy], 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("rec", type=int); ap.add_argument("t0", type=int); ap.add_argument("t1", type=int); ap.add_argument("out"); ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--windows"); a = ap.parse_args(); os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    sys.path.insert(0, str(Path.home() / "lidar_work/shims")); os.chdir(CODA / "tools"); sys.path.insert(0, str(CODA / "tools"))
    import torch, logging
    from rosbags.highlevel import AnyReader
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets import DatasetTemplate
    from pcdet.models import build_network, load_data_to_gpu
    cfg_from_yaml_file(CFG, cfg); log = logging.getLogger("cp"); log.addHandler(logging.NullHandler())
    cfg.DATA_CONFIG.DATA_PROCESSOR = [d for d in cfg.DATA_CONFIG.DATA_PROCESSOR if d.NAME != "transform_points_to_voxels_placeholder"]   # the coda fork has no placeholder step; grid / voxel size are set below
    class Mem(DatasetTemplate):
        def __init__(self): super().__init__(dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, training=False, root_path=Path("."), logger=log)
        def get(self, pts, i): return self.prepare_data(data_dict={"points": pts, "frame_id": i})
    ds = Mem(); vs = np.array([0.2, 0.2, 8.0]); ds.voxel_size = vs.tolist(); ds.grid_size = np.round((ds.point_cloud_range[3:6] - ds.point_cloud_range[0:3]) / vs).astype(np.int64)
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=ds); sd = torch.load(str(CKPT), map_location="cpu", weights_only=True)["model_state"]; r_ = model.load_state_dict(sd, strict=False)
    print("missing", len(r_.missing_keys), r_.missing_keys[:4], "unexpected", len(r_.unexpected_keys), r_.unexpected_keys[:4], flush=True); model.cuda().eval(); ped = cfg.CLASS_NAMES.index("pedestrian")
    wins = json.loads(Path(a.windows).read_text()) if a.windows else [dict(clip="", rec=a.rec, t0=a.t0, t1=a.t1)]; rows = []; n = 0; t_start = time.time()
    for w in wins:
        bag = find_bag(w["rec"]); odom = []
        with AnyReader([bag]) as r:
            for c, t, raw in r.messages(connections=[c for c in r.connections if c.topic == "/odom"], start=w["t0"] - HIST_NS - 1_000_000_000, stop=w["t1"] + 1_000_000_000):
                po = r.deserialize(raw, c.msgtype).pose.pose; odom.append((int(t), po.position.x, po.position.y, quat_yaw(po.orientation)))
        odom = np.array(odom, np.float64); ot, oyaw = odom[:, 0], np.unwrap(odom[:, 3]); pose_at = lambda t: (np.interp(t, ot, odom[:, 1]), np.interp(t, ot, odom[:, 2]), np.interp(t, ot, oyaw))
        hist = deque(maxlen=SWEEPS); gz_hist = []
        with AnyReader([bag]) as r:
            conns = [c for c in r.connections if c.topic == "/velodyne_points"]
            for c, t, raw in r.messages(connections=conns, start=w["t0"] - HIST_NS, stop=w["t1"]):
                pts = cloud(r.deserialize(raw, c.msgtype)); pts = pts[np.hypot(pts[:, 0], pts[:, 1]) > 0.8]; hist.append((int(t), pts, pose_at(float(t))))
                if t < w["t0"]: continue
                near = pts[np.hypot(pts[:, 0], pts[:, 1]) < 12]
                if len(near): gz_hist.append(np.percentile(near[:, 2], 2))
                gz = float(np.median(gz_hist[-100:])) if gz_hist else -0.86 - 0.4; now = hist[-1]; P, D = [], []
                for tt, p, pose in hist: P.append(np.c_[to_current(p, pose, now[2]), p[:, 2:]]); D.append(np.full(len(p), (now[0] - tt) / 1e9, np.float32))
                P, D = np.concatenate(P), np.concatenate(D); xyz = np.stack([-P[:, 1], P[:, 0], P[:, 2] - gz - NS_SENSOR_HEIGHT], 1)
                pts5 = np.concatenate([xyz, P[:, 3:4], D[:, None]], 1).astype(np.float32); d = ds.collate_batch([ds.get(pts5, n)]); load_data_to_gpu(d)
                with torch.no_grad(): pred, _ = model.forward(d)
                p = pred[0]; b = p["pred_boxes"].cpu().numpy(); sc = p["pred_scores"].cpu().numpy(); lb = p["pred_labels"].cpu().numpy()
                for k in range(len(b)): rows.append((w["clip"], int(t), n, cfg.CLASS_NAMES[int(lb[k]) - 1], float(sc[k]), float(b[k, 1]), float(-b[k, 0]), float(b[k, 2]), float(b[k, 3]), float(b[k, 4]), float(b[k, 5]), float(b[k, 6] - np.pi / 2)))
                n += 1
    df = pd.DataFrame(rows, columns=["clip", "t_ns", "scan", "cls", "score", "bx", "by", "bz", "dx", "dy", "dz", "yaw_v"]); df.to_parquet(a.out); print(f"{n} scans, {len(df)} boxes, {int((df.cls == 'pedestrian').sum())} pedestrians in {time.time() - t_start:.0f} s ({n / (time.time() - t_start):.1f} scans/s)")


if __name__ == "__main__": main()
