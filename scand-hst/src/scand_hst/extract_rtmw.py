"""RTMW3D-x (133 whole-body keypoints, top-down) on the SAME person boxes the BlazePose pass used. Run in ~/venvs/rtmw (rtmlib + onnxruntime-gpu); weights models/rtmw3d-x.onnx
(third-party ONNX conversion of the official checkpoint, sha256 recorded in reports/rtmw3d_compare.json). The detector is NOT used: boxes come from our YOLO12m/ByteTrack/SNS boxes.
Outputs per (frame, person): kp2d [133,2] full-image pixels, score [133], kp3d [133,3] as rtmlib decodes it (x,y in crop-input pixels, z rescaled by rtmlib's z_range; units NOT verified).
Usage: CUDA_VISIBLE_DEVICES=1 python -m scand_hst.extract_rtmw sns   # all 60 SNS clips, boxes from sns_all/features, frames from sns_all/rows"""
import sys
from pathlib import Path
import cv2, numpy as np

WS = Path(__file__).resolve().parents[3]
MODEL = WS / "scand-hst" / "models" / "rtmw3d-x.onnx"


def make_model(device="cuda"):
    from rtmlib import RTMPose3d
    return RTMPose3d(str(MODEL), model_input_size=(288, 384), backend="onnxruntime", device=device)


def extract(model, image_bgr, bbox):
    kp, sc, _, kp2d = model(image_bgr, bboxes=[list(map(float, bbox))])
    return kp2d[0].astype(np.float32), sc[0].astype(np.float32), kp[0].astype(np.float32)


def run_sns(device="cpu"):
    import pandas as pd
    base = WS / "datasets/scand_stars_aligned/v0_pilot/sns_all"; out = WS / "datasets/scand_stars_aligned/v1_rtmw/sns"; out.mkdir(parents=True, exist_ok=True)
    m = make_model(device); n = 0
    for f in sorted((base / "features").glob("*.npz")):
        z = np.load(f, allow_pickle=True); rows = pd.read_parquet(base / "rows" / f"{f.stem}.parquet")
        img = rows.drop_duplicates("frame_index").sort_values("frame_index").image_file.tolist()
        P, T = z["box"].shape[:2]; kp2d = np.full((P, T, 133, 2), np.nan, np.float32); sc = np.zeros((P, T, 133), np.float32); kp3 = np.full((P, T, 133, 3), np.nan, np.float32)
        for t in range(T):
            im = cv2.imread(str(WS / "datasets" / img[t]))
            for p in range(P):
                if z["track_present"][p, t]:
                    kp2d[p, t], sc[p, t], kp3[p, t] = extract(m, im, z["box"][p, t]); n += 1
        np.savez_compressed(out / f"{f.stem}.npz", kp2d=kp2d, score=sc, kp3d=kp3, present=z["track_present"], person_ids=z["person_ids"])
    print("person-frames", n)


MIN_POSE_BOX_H = 80  # same box-height floor the BlazePose pass used (bulk.py)


def run_bag(rec, device="cuda", model=None):
    """RTMW3D on every camera_people row of recording `rec` whose box height >= 80 px. Output v1_bulk/rec<rec>/rtmw3d.npz row-aligned with camera_people.parquet:
    kp2d [n,133,2] f16 (full-image px), score [n,133] f16, kp3d [n,133,3] f16 (rtmlib decode, units unverified), done [n] bool. Resumable (meta_rtmw3d.json is written last)."""
    import json, time
    import pandas as pd
    from rosbags.highlevel import AnyReader
    from .bag_inventory import BAG_DIR, recording_number

    out = WS / "datasets/scand_stars_aligned/v1_bulk" / f"rec{rec}"
    if (out / "meta_rtmw3d.json").exists():
        return json.loads((out / "meta_rtmw3d.json").read_text())
    df = pd.read_parquet(out / "camera_people.parquet"); t0 = time.time(); n = len(df)
    kp2d = np.full((n, 133, 2), np.nan, np.float16); sc = np.zeros((n, 133), np.float16); kp3 = np.full((n, 133, 3), np.nan, np.float16); done = np.zeros(n, bool)
    if n and "y0" in df:
        need = df[(df.y1 - df.y0) >= MIN_POSE_BOX_H]; by_msg = {int(k): g for k, g in need.groupby("img_msg")}
        model = model or make_model(device); bag = next(p for p in BAG_DIR.glob("*.bag") if recording_number(p) == rec); n_img = 0
        with AnyReader([bag]) as r:
            conns = [c for c in r.connections if c.topic == "/image_raw/compressed"]
            for c, t, raw in r.messages(connections=conns):
                n_img += 1; g = by_msg.get(n_img - 1)
                if g is None:
                    continue
                m = r.deserialize(raw, c.msgtype); img = cv2.imdecode(np.frombuffer(bytes(m.data), np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                for i, row in zip(g.index.values, g.itertuples()):
                    assert int(row.t_ns) == int(t), (rec, n_img, row.t_ns, t)  # row <-> message alignment guard
                    kp2d[i], sc[i], kp3[i] = extract(model, img, (row.x0, row.y0, row.x1, row.y1)); done[i] = True
    np.savez_compressed(out / "rtmw3d.npz", kp2d=kp2d, score=sc, kp3d=kp3, done=done)
    meta = {"recording": rec, "rows": int(n), "rows_done": int(done.sum()), "min_box_h": MIN_POSE_BOX_H, "model": "rtmw3d-x.onnx", "wall_s": round(time.time() - t0, 1)}
    (out / "meta_rtmw3d.json").write_text(json.dumps(meta)); return meta


def run_bulk(worker, n_workers, device="cuda"):
    recs = sorted(int(p.parent.name[3:]) for p in (WS / "datasets/scand_stars_aligned/v1_bulk").glob("rec*/camera_people.parquet"))
    m = make_model(device)
    for rec in recs[worker::n_workers]:
        print(rec, run_bag(rec, device, m), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "bulk":
        run_bulk(int(sys.argv[2]), int(sys.argv[3]))
    else:
        run_sns()
