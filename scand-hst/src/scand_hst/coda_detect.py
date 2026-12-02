"""CODa-16 PV-RCNN (ut-amrl/coda-models @ c9a12d7 + torch2 compat patch; official checkpoint coda16_allclass_bestoracle.pth, config cfgs/da-coda-coda_models/waymocenterhead/pvrcnn_allclass16full_finetune_headfull.yaml)
on SCAND Velodyne scans. Run in ~/venvs/lidardets (not the scand-hst venv).
Input: one /velodyne_points scan (record time t_ns), points in the Velodyne frame (x forward, y left, z up = CODa's sensor-frame convention), xyz only (the config's used_feature_list is x, y, z), no SHIFT_COOR (that shift is for JRDB / nuScenes targets), no sweep accumulation.
Output: parquet with one row per kept box (all 56 classes, class name, score >= 0.1): t_ns, scan, cls, score, x, y, z, l, w, h, yaw (Velodyne frame, x y z = box centre).
Usage: python -m scand_hst.coda_detect REC T0_NS T1_NS OUT.parquet [--gpu 0]   (PYTHONPATH must contain scand-hst/src only for bag_inventory; this file needs only rosbags, numpy, pcdet)"""
from scand_hst import paths as _P  # noqa: E402
import argparse, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd

CODA = Path.home() / "lidar_work/coda-models"; CKPT = Path.home() / "lidar_work/ckpts/coda16_allclass_bestoracle.pth"; CFG = "cfgs/da-coda-coda_models/waymocenterhead/pvrcnn_allclass16full_finetune_headfull.yaml"
BAG_DIR = (_P.DATA / "scand")


def find_bag(rec):
    for p in BAG_DIR.rglob("*.bag"):
        if p.stem.rsplit("_", 1)[-1] == str(rec): return p
    raise FileNotFoundError(rec)


def cloud_xyz(m):
    n = m.width * m.height; buf = np.frombuffer(bytes(m.data), np.uint8).reshape(n, m.point_step); f = {x.name: x.offset for x in m.fields}
    g = lambda k: np.ascontiguousarray(buf[:, f[k]:f[k] + 4]).view(np.float32).ravel() if k in f else np.zeros(n, np.float32)
    return np.stack([g("x"), g("y"), g("z"), g("intensity")], 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("rec", type=int); ap.add_argument("t0", type=int); ap.add_argument("t1", type=int); ap.add_argument("out"); ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--bag"); ap.add_argument("--windows"); a = ap.parse_args(); os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    import torch, logging
    from rosbags.highlevel import AnyReader
    os.chdir(CODA / "tools"); sys.path.insert(0, str(CODA / "tools"))
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets import DatasetTemplate
    from pcdet.models import build_network, load_data_to_gpu
    cfg_from_yaml_file(CFG, cfg); log = logging.getLogger("coda"); log.addHandler(logging.NullHandler())
    class Mem(DatasetTemplate):
        def __init__(self): super().__init__(dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, training=False, root_path=Path("."), logger=log)
        def get(self, pts, i): return self.prepare_data(data_dict={"points": pts, "frame_id": i})
    ds = Mem(); model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=ds)
    ck = torch.load(str(CKPT), map_location="cpu", weights_only=False); sd = ck.get("model_state", ck); miss = model.load_state_dict(sd, strict=False); print("missing", len(miss.missing_keys), "unexpected", len(miss.unexpected_keys), flush=True)
    model.cuda().eval(); rows = []; t_start = time.time(); n = 0
    import json
    wins = json.loads(Path(a.windows).read_text()) if a.windows else [dict(clip="", rec=a.rec, t0=a.t0, t1=a.t1)]
    for w in wins:
        bag = Path(a.bag) if a.bag else find_bag(w["rec"])
        with AnyReader([bag]) as r:
            conns = [c for c in r.connections if c.topic == "/velodyne_points"]
            for c, t, raw in r.messages(connections=conns, start=w["t0"], stop=w["t1"]):
                pts = cloud_xyz(r.deserialize(raw, c.msgtype)); pts = pts[np.isfinite(pts).all(1)]; d = ds.collate_batch([ds.get(pts, n)]); load_data_to_gpu(d)
                with torch.no_grad(): pred, _ = model.forward(d)
                p = pred[0]; b = p["pred_boxes"].cpu().numpy(); sc = p["pred_scores"].cpu().numpy(); lb = p["pred_labels"].cpu().numpy()
                for k in range(len(b)): rows.append((w["clip"], int(t), n, cfg.CLASS_NAMES[int(lb[k]) - 1], float(sc[k]), *[float(v) for v in b[k, :7]]))
                n += 1
    df = pd.DataFrame(rows, columns=["clip", "t_ns", "scan", "cls", "score", "x", "y", "z", "l", "w", "h", "yaw"]); df.to_parquet(a.out); print(f"{n} scans, {len(df)} boxes, {int((df.cls == 'Pedestrian').sum())} pedestrians in {time.time() - t_start:.0f} s ({n / (time.time() - t_start):.1f} scans/s)")


if __name__ == "__main__": main()
