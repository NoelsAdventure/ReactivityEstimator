"""Camera side of the 'best models' bird's-eye video: ViTDet-H person boxes (PHALP detector, score > 0.8) on the camera frames of a window (the same frames the YOLO pipeline used: camera_people.parquet frame times),
a plain IoU tracker (Hungarian on IoU >= 0.3, gap 5 frames) for ids, HMR2.0b on every box -> ground position in the robot frame (depth rescaled to the camera focal length, same pitch/yaw as the foot point, plus a constant +0.22 m forward correction = the median forward bias of HMR2 against VoxelNeXt over 412,493 observations),
body and head yaw from the 3D joints (formulas of extract_pose.py) and the 17 COCO joints projected back to the image.
Usage (phalp venv): PYOPENGL_PLATFORM=egl PYTHONPATH=<4D-Humans> python -m scand_hst.best_cam_extract REC START_S SECONDS OUT.parquet"""
import sys, os
import cv2, numpy as np, pandas as pd, torch
from scipy.optimize import linear_sum_assignment
from rosbags.highlevel import AnyReader
from . import match_core as mc, unify_assoc as A
from .bag_inventory import BAG_DIR, recording_number
from .calib_k import K
from .sns_det_run import build as build_det, detect
from .sns_hmr2_run import load_model, cam_crop_to_full
from .pose_common import MAP

FWD_CORR = 0.22; J = {"Lear": 3, "Rear": 4, "Lsho": 5, "Rsho": 6, "Lhip": 11, "Rhip": 12}


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1]); x1, y1 = min(a[2], b[2]), min(a[3], b[3]); i = max(0, x1 - x0) * max(0, y1 - y0); return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def extract(rec, want, t_first, t_last, detector, model, cfg, dev):
    """ViTDet-H + HMR2 + IoU tracking on the camera frames whose record time is in `want` (set of ns) of one recording; returns a DataFrame (t_ns, box, score, rx, ry, ox, oy, body_yaw, head_yaw, kp, trk)."""
    from hmr2.datasets.vitdet_dataset import ViTDetDataset
    cal = mc._lidar_cal(); h_, pitch, yaw = cal; bag = next(p for p in BAG_DIR.glob("*.bag") if recording_number(p) == rec); rows = []
    with AnyReader([bag]) as r:
        conns = [c for c in r.connections if c.topic == "/image_raw/compressed"]
        for c, t, raw in r.messages(connections=conns, start=t_first, stop=t_last + 1):
            t = int(t)
            if t not in want: continue
            img = cv2.imdecode(np.frombuffer(bytes(r.deserialize(raw, c.msgtype).data), np.uint8), 1); b, s = detect("vitdet", detector, img); k = s > 0.8; b, s = b[k], s[k]
            if len(b) == 0: continue
            ds = ViTDetDataset(cfg, img, b.astype(np.float32)); H, W = img.shape[:2]
            batch = torch.utils.data.default_collate([ds[i] for i in range(len(ds))]); batch = {a: (v.to(dev) if torch.is_tensor(v) else v) for a, v in batch.items()}
            with torch.no_grad(): o = model(batch)
            isz = batch["img_size"].float(); fv = cfg.EXTRA.FOCAL_LENGTH / cfg.MODEL.IMAGE_SIZE * isz.max(); tf = cam_crop_to_full(o["pred_cam"], batch["box_center"].float(), batch["box_size"].float(), isz, fv); J3 = o["pred_keypoints_3d"]; P3 = J3 + tf[:, None, :]; uv = torch.stack([fv * P3[..., 0] / P3[..., 2] + W / 2, fv * P3[..., 1] / P3[..., 2] + H / 2], -1).cpu().numpy(); pel = J3[:, 39].cpu().numpy(); J3 = J3.cpu().numpy(); tf = tf.cpu().numpy()
            sc = K["fx"] / float(fv); X, Y, Z = tf[:, 0] + pel[:, 0], tf[:, 1] + pel[:, 1], sc * tf[:, 2] + pel[:, 2]; xr = -Y * np.sin(pitch) + Z * np.cos(pitch) + FWD_CORR; yr = -X; rx = np.cos(yaw) * xr - np.sin(yaw) * yr; ry = np.sin(yaw) * xr + np.cos(yaw) * yr
            idx = MAP["op25_smpl44"]; k3 = J3[:, idx]; sh = (k3[:, J["Rsho"]] - k3[:, J["Lsho"]]) + (k3[:, J["Rhip"]] - k3[:, J["Lhip"]]); ear = k3[:, J["Rear"]] - k3[:, J["Lear"]]
            body = np.arctan2(sh[:, 2], sh[:, 0]); head = np.arctan2(ear[:, 2], ear[:, 0])   # camera yaw psi = atan2 + pi/2; robot angle = psi - pi/2 = atan2
            x0, y0, a0 = mc.pose_at(rec, float(t)); ox = x0 + np.cos(a0) * rx - np.sin(a0) * ry; oy = y0 + np.sin(a0) * rx + np.cos(a0) * ry
            for i in range(len(b)): rows.append(dict(t_ns=t, x0=b[i, 0], y0=b[i, 1], x1=b[i, 2], y1=b[i, 3], score=float(s[i]), rx=rx[i], ry=ry[i], ox=ox[i], oy=oy[i], body_yaw=body[i], head_yaw=head[i], kp=uv[i][idx].reshape(-1).tolist()))
    df = pd.DataFrame(rows)
    if not len(df): return df.assign(trk=[])
    df = df.sort_values("t_ns").reset_index(drop=True); tracks = []; nid = 0; df["trk"] = -1
    for t, g in df.groupby("t_ns", sort=True):
        ix = g.index.values; B = g[["x0", "y0", "x1", "y1"]].values; M = np.ones((len(tracks), len(ix)))
        for a, tr in enumerate(tracks):
            for b_ in range(len(ix)): M[a, b_] = 1 - iou(tr["box"], B[b_])
        asg = {}
        if len(tracks) and len(ix):
            ri, ci = linear_sum_assignment(M); asg = {b_: a for a, b_ in zip(ri, ci) if M[a, b_] <= 0.7}
        for b_ in range(len(ix)):
            if b_ in asg: tr = tracks[asg[b_]]; tr["box"], tr["age"] = B[b_], 0; df.loc[ix[b_], "trk"] = tr["id"]
            else: tracks.append(dict(id=nid, box=B[b_], age=0)); df.loc[ix[b_], "trk"] = nid; nid += 1
        for tr in tracks: tr["age"] += 1
        tracks = [tr for tr in tracks if tr["age"] <= 6]
    return df


def main():
    rec, start, secs, out = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]; os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    d = A.BULK / f"rec{rec}"; cam = pd.read_parquet(d / "camera_people.parquet"); det_ = pd.read_parquet(d / "lidar_det.parquet"); t_first = int(det_.groupby("scan").t_ns.first().iloc[0]) + int(start * 1e9); t_last = t_first + int(secs * 1e9)
    ct = np.sort(cam.t_ns.unique()); want = set(int(t) for t in ct[(ct >= t_first) & (ct <= t_last)]); detector, _ = build_det("vitdet"); model, cfg = load_model(); dev = torch.device("cuda"); model = model.to(dev).eval()
    df = extract(rec, want, t_first, t_last, detector, model, cfg, dev); df.to_parquet(out); print(len(df), "boxes", df.trk.nunique(), "tracks", flush=True)


if __name__ == "__main__": main()
