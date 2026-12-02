"""HMR2.0b on the YOLO12m camera boxes that are part of a camera-LiDAR pair (v1_camlidar/rec<N>/{frame_matches,pairs}.parquet), on the bag frame at the box's own time (camera_people.t_ns = /image_raw/compressed record time).
Same model, preprocessing, cam_crop_to_full and pelvis keypoint as sns_hmr2_run.py. Output v1_camlidar/rec<N>/hmr2.parquet (cam_row, tx, ty, tz at f_virt, pelvis xyz, pred_cam).
Usage: PYOPENGL_PLATFORM=egl PYTHONPATH=<4D-Humans> python -m scand_hst.cam_lidar_hmr2 --gpu 0 --recordings 101 ... | --shard i n   (shard over recordings sorted by size, round robin)"""
import argparse, os, time
import cv2, numpy as np, pandas as pd, torch
from rosbags.highlevel import AnyReader
from . import match_core as mc, unify_assoc as A
from .bag_inventory import BAG_DIR, recording_number
from .cam_lidar_pair import OUTD
from .sns_hmr2_run import load_model, cam_crop_to_full


def paired_rows(rec):
    fm = pd.read_parquet(OUTD / f"rec{rec}/frame_matches.parquet"); pr = pd.read_parquet(OUTD / f"rec{rec}/pairs.parquet")
    if not len(pr): return None
    return fm.merge(pr[["cam_track", "lidar_track"]], on=["cam_track", "lidar_track"])


def run_rec(rec, model, cfg, dev, bs=96, pm=None):
    from hmr2.datasets.vitdet_dataset import ViTDetDataset
    pm = paired_rows(rec) if pm is None else pm
    if pm is None or not len(pm): return None
    cam = pd.read_parquet(A.BULK / f"rec{rec}/camera_people.parquet"); want = {int(t): g.cam_row.values for t, g in pm.groupby("t_ns")}; ts = np.array(sorted(want)); bag = next(p for p in BAG_DIR.glob("*.bag") if recording_number(p) == rec)
    items, meta, out = [], [], []
    def flush():
        if not items: return
        batch = torch.utils.data.default_collate(items); batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}
        with torch.no_grad(): o = model(batch)
        c = o["pred_cam"]; bc, bsz, isz = batch["box_center"].float(), batch["box_size"].float(), batch["img_size"].float(); fv = cfg.EXTRA.FOCAL_LENGTH / cfg.MODEL.IMAGE_SIZE * isz.max()
        tf = cam_crop_to_full(c, bc, bsz, isz, fv).cpu().numpy(); pel = o["pred_keypoints_3d"][:, 25 + 14].cpu().numpy(); c = c.cpu().numpy()
        for n, cr in enumerate(meta): out.append((cr, *c[n], *tf[n], *pel[n], float(fv)))
        items.clear(); meta.clear()
    with AnyReader([bag]) as r:
        conns = [c for c in r.connections if c.topic == "/image_raw/compressed"]
        for cn, t, raw in r.messages(connections=conns, start=int(ts.min()), stop=int(ts.max()) + 1):
            t = int(t)
            if t not in want: continue
            img = cv2.imdecode(np.frombuffer(bytes(r.deserialize(raw, cn.msgtype).data), np.uint8), 1); rows = cam.iloc[want[t]]; boxes = rows[["x0", "y0", "x1", "y1"]].values.astype(np.float32); ds = ViTDetDataset(cfg, img, boxes)
            for i in range(len(ds)): items.append(ds[i]); meta.append(int(want[t][i]))
            if len(items) >= bs: flush()
    flush()
    return pd.DataFrame(out, columns=["cam_row", "pcam_s", "pcam_tx", "pcam_ty", "tx", "ty", "tz", "pel_x", "pel_y", "pel_z", "f_virt"]).astype("float64").assign(cam_row=lambda d: d.cam_row.astype(int))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--recordings", type=int, nargs="*"); ap.add_argument("--shard", type=int, nargs=2); a = ap.parse_args(); os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    recs = a.recordings or sorted(int(p.name[3:]) for p in OUTD.glob("rec*") if (p / "pairs.parquet").exists())
    if a.shard:
        sizes = {r: (len(paired_rows(r)) if paired_rows(r) is not None else 0) for r in recs}; order = sorted(recs, key=lambda r: -sizes[r]); recs = order[a.shard[0]::a.shard[1]]
    model, cfg = load_model(); dev = torch.device("cuda"); model = model.to(dev).eval()
    for rec in recs:
        f = OUTD / f"rec{rec}/hmr2.parquet"
        if f.exists(): continue
        t0 = time.time(); d = run_rec(rec, model, cfg, dev)
        if d is None: continue
        d.to_parquet(f); print(f"rec {rec}: {len(d)} boxes in {time.time() - t0:.0f} s ({len(d) / (time.time() - t0):.0f}/s)", flush=True)
