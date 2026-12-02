"""Camera side of the recommended dataset for ALL SCAND bags: ViTDet-H person boxes (PHALP detector, score > 0.8) on the SAME frames the YOLO12m pipeline used (every third /image_raw/compressed message, bulk.py stride 3),
IoU-tracker ids (Hungarian on IoU >= 0.3, gap 6 frames), and HMR2.0b on every box: ground position in the robot frame (depth rescaled to the camera focal length, pitch/yaw of the lidar-fitted ground model; NO forward correction stored),
body and head facing yaw (robot-frame angle) from the 3D joints, and the 17 COCO joints (2D image pixels and 3D model-frame metres).
Output datasets/scand_stars_aligned/v2_best/rec<N>/camera_people_best.parquet (+ kp.npz aligned row by row, + meta.json). Resumable (meta.json = finished). GPU temperature guard: pauses above 90 C until 86 C.
Usage (phalp venv): PYOPENGL_PLATFORM=egl PYTHONPATH=<4D-Humans> python -m scand_hst.best_bags --gpu 0 --shard I N | --recordings 101 ...  [--max-frames K]"""
import argparse, json, os, subprocess, time
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch
from scipy.optimize import linear_sum_assignment
from rosbags.highlevel import AnyReader
from . import match_core as mc, unify_assoc as A
from .bag_inventory import BAG_DIR, recording_number
from .calib_k import K
from .sns_det_run import build as build_det, detect
from .sns_hmr2_run import load_model, cam_crop_to_full
from .pose_common import MAP
from .best_cam_extract import iou
from detectron2.data import transforms as T

OUT = A.UNI.parent / "v2_best"; STRIDE = 3; BATCH = 128; J = {"Lear": 3, "Rear": 4, "Lsho": 5, "Rsho": 6, "Lhip": 11, "Rhip": 12}


def detect16(detector, img):
    """ViTDet-H person boxes (score > 0.8) with fp16 autocast: 4.2x faster than fp32, boxes identical to 4 decimals of IoU (vitdet_bench.py)."""
    if detector.input_format == "RGB": img = img[:, :, ::-1]   # same as DefaultPredictor_Lazy.__call__: the model expects RGB
    h, w = img.shape[:2]; im = detector.aug(T.AugInput(img)).apply_image(img); inp = {"image": torch.as_tensor(im.astype("float32").transpose(2, 0, 1)), "height": h, "width": w}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16): ins = detector.model([inp])[0]["instances"]
    k = (ins.pred_classes == 0) & (ins.scores > 0.8); return ins.pred_boxes.tensor[k].float().cpu().numpy(), ins.scores[k].float().cpu().numpy()


def throttle(gpu):
    while True:
        try: t = int(subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip())
        except Exception: return
        if t <= 90: return
        print(f"gpu {gpu} at {t} C, pausing", flush=True)
        while t > 86:
            time.sleep(20); t = int(subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip())


def run_rec(rec, detector, model, cfg, dev, gpu, max_frames=None):
    from hmr2.datasets.vitdet_dataset import ViTDetDataset
    out = OUT / f"rec{rec}"
    if (out / "meta.json").exists(): return None
    out.mkdir(parents=True, exist_ok=True); bag = next(p for p in BAG_DIR.glob("*.bag") if recording_number(p) == rec); cal = mc._lidar_cal(); h_, pitch, yaw = cal; idx = MAP["op25_smpl44"]
    rows, kp2, kp3, items, pend = [], [], [], [], []; tracks, nid = [], 0; t_start = time.time(); n_img = n_proc = 0

    def flush():
        if not items: return
        batch = torch.utils.data.default_collate(items); batch = {a: (v.to(dev) if torch.is_tensor(v) else v) for a, v in batch.items()}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16): o = model(batch)
        o = {a: (v.float() if torch.is_tensor(v) else v) for a, v in o.items()}
        isz = batch["img_size"].float(); fv = cfg.EXTRA.FOCAL_LENGTH / cfg.MODEL.IMAGE_SIZE * isz.max(); tf = cam_crop_to_full(o["pred_cam"], batch["box_center"].float(), batch["box_size"].float(), isz, fv)
        J3 = o["pred_keypoints_3d"]; P3 = J3 + tf[:, None, :]; W = isz[:, 0:1]; H = isz[:, 1:2]; uv = torch.stack([fv * P3[..., 0] / P3[..., 2] + W / 2, fv * P3[..., 1] / P3[..., 2] + H / 2], -1).cpu().numpy(); pel = J3[:, 39].cpu().numpy(); J3 = J3.cpu().numpy(); tf = tf.cpu().numpy()
        sc = K["fx"] / float(fv); X, Y, Z = tf[:, 0] + pel[:, 0], tf[:, 1] + pel[:, 1], sc * tf[:, 2] + pel[:, 2]; xr = -Y * np.sin(pitch) + Z * np.cos(pitch); yr = -X; rx = np.cos(yaw) * xr - np.sin(yaw) * yr; ry = np.sin(yaw) * xr + np.cos(yaw) * yr
        k3 = J3[:, idx]; sh = (k3[:, J["Rsho"]] - k3[:, J["Lsho"]]) + (k3[:, J["Rhip"]] - k3[:, J["Lhip"]]); ear = k3[:, J["Rear"]] - k3[:, J["Lear"]]; body = np.arctan2(sh[:, 2], sh[:, 0]); head = np.arctan2(ear[:, 2], ear[:, 0])
        for n, ri in enumerate(pend):
            r = rows[ri]; r.update(rx=float(rx[n]), ry=float(ry[n]), body_yaw=float(body[n]), head_yaw=float(head[n]), tx=float(tf[n, 0]), ty=float(tf[n, 1]), tz=float(tf[n, 2]), pel_x=float(pel[n, 0]), pel_y=float(pel[n, 1]), pel_z=float(pel[n, 2]), f_virt=float(fv)); kp2.append((ri, uv[n][idx])); kp3.append((ri, k3[n]))
        items.clear(); pend.clear()

    with AnyReader([bag]) as r:
        conns = [c for c in r.connections if c.topic == "/image_raw/compressed"]
        if not conns: (out / "meta.json").write_text(json.dumps(dict(recording=rec, has_front_camera=False))); return dict(recording=rec, frames=0)
        for c, t, raw in r.messages(connections=conns):
            n_img += 1
            if (n_img - 1) % STRIDE: continue
            n_proc += 1
            if max_frames and n_proc > max_frames: break
            if n_proc % 400 == 0: throttle(gpu)
            img = cv2.imdecode(np.frombuffer(bytes(r.deserialize(raw, c.msgtype).data), np.uint8), 1)
            if img is None: continue
            b, s = detect16(detector, img)
            if len(b) == 0:
                for tr in tracks: tr["age"] += 1
                tracks = [tr for tr in tracks if tr["age"] <= 6]; continue
            M = np.ones((len(tracks), len(b))); asg = {}
            for a, tr in enumerate(tracks):
                for j in range(len(b)): M[a, j] = 1 - iou(tr["box"], b[j])
            if len(tracks):
                ri_, ci_ = linear_sum_assignment(M); asg = {j: a for a, j in zip(ri_, ci_) if M[a, j] <= 0.7}
            ids = []
            for j in range(len(b)):
                if j in asg: tr = tracks[asg[j]]; tr["box"], tr["age"] = b[j], 0; ids.append(tr["id"])
                else: tracks.append(dict(id=nid, box=b[j], age=0)); ids.append(nid); nid += 1
            for tr in tracks: tr["age"] += 1
            tracks = [tr for tr in tracks if tr["age"] <= 6]
            ds = ViTDetDataset(cfg, img, b.astype(np.float32)); H, W = img.shape[:2]; x0, y0, a0 = mc.pose_at(rec, float(t))
            for j in range(len(b)):
                rows.append(dict(frame=n_proc - 1, img_msg=n_img - 1, t_ns=int(t), track=int(ids[j]), score=float(s[j]), x0=float(b[j, 0]), y0=float(b[j, 1]), x1=float(b[j, 2]), y1=float(b[j, 3]), rob_x=float(x0), rob_y=float(y0), rob_a=float(a0))); items.append(ds[j]); pend.append(len(rows) - 1)
                if len(items) >= BATCH: flush()
    flush()
    df = pd.DataFrame(rows)
    if len(df):
        df["ox"] = df.rob_x + np.cos(df.rob_a) * df.rx - np.sin(df.rob_a) * df.ry; df["oy"] = df.rob_y + np.sin(df.rob_a) * df.rx + np.cos(df.rob_a) * df.ry
        order = {ri: n for n, (ri, _) in enumerate(kp2)}; a2 = np.full((len(df), 17, 2), np.nan, np.float32); a3 = np.full((len(df), 17, 3), np.nan, np.float32)
        for ri, v in kp2: a2[ri] = v
        for ri, v in kp3: a3[ri] = v
        np.savez_compressed(out / "kp.npz", kp2d=a2, kp3d=a3)
    df.to_parquet(out / "camera_people_best.parquet", index=False); meta = dict(recording=rec, has_front_camera=True, image_msgs_read=n_img, frames_processed=n_proc, boxes=int(len(df)), tracks=int(df.track.nunique()) if len(df) else 0, seconds=round(time.time() - t_start, 1), detector="ViTDet-H cascade_mask_rcnn_vitdet_h f328730692 (score>0.8, fp16 autocast)", skeleton="HMR2.0b epoch=35-step=1000000 (fp16 autocast)", note="positions have NO forward correction; HMR2 median forward offset vs VoxelNeXt is about -0.22 m")
    (out / "meta.json").write_text(json.dumps(meta)); return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--recordings", type=int, nargs="*"); ap.add_argument("--shard", type=int, nargs=2); ap.add_argument("--max-frames", type=int); a = ap.parse_args(); os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    metas = {int(p.parent.name[3:]): json.loads(p.read_text()) for p in A.BULK.glob("rec*/meta.json")}; recs = a.recordings or sorted(r for r, m in metas.items() if m.get("has_front_camera"))
    if a.shard: order = sorted(recs, key=lambda r: -metas[r].get("frames_processed", 0)); recs = order[a.shard[0]::a.shard[1]]
    detector, _ = build_det("vitdet"); model, cfg = load_model(); dev = torch.device("cuda"); model = model.to(dev).eval(); print("recordings", len(recs), flush=True)
    for rec in recs:
        t0 = time.time(); m = run_rec(rec, detector, model, cfg, dev, a.gpu, a.max_frames)
        if m: print(f"rec {rec}: {m.get('frames_processed', 0)} frames, {m.get('boxes', 0)} boxes in {time.time() - t0:.0f} s", flush=True)
