"""ViTDet-H + HMR2 + IoU tracks for the SNS clip windows (the camera frames of camera_people.parquet inside the window plus the exact bag frame of every SNS step), one parquet per clip.
Usage (phalp venv): PYOPENGL_PLATFORM=egl PYTHONPATH=<4D-Humans> python -m scand_hst.best_cam_clips CLIP [CLIP ...]  -> reports/dataset_compare/best_cam_<clip>.parquet"""
import os, sys, json
import numpy as np, pandas as pd, torch
from . import unify_assoc as A
from .best_cam_extract import extract
from .sns_det_run import build as build_det
from .sns_hmr2_run import load_model
from .sns_lidar_coverage import step_times, WJ
from .sns_det_refs import OUT as DET

if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0"); wins = {w["clip"]: w for w in json.loads(WJ.read_text())}; st = step_times(); detector, _ = build_det("vitdet"); model, cfg = load_model(); dev = torch.device("cuda"); model = model.to(dev).eval()
    for clip in sys.argv[1:]:
        w = wins[clip]; rec = w["rec"]; cam = pd.read_parquet(A.BULK / f"rec{rec}/camera_people.parquet"); ct = np.sort(cam.t_ns.unique()); want = set(int(t) for t in ct[(ct >= w["t0"]) & (ct <= w["t1"])]) | set(int(t) for t in st[clip])
        df = extract(rec, want, w["t0"], w["t1"], detector, model, cfg, dev); df.to_parquet(DET.parent / f"dataset_compare/best_cam_{clip}.parquet"); print(clip, len(df), "boxes", df.trk.nunique(), "tracks", flush=True)
