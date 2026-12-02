"""HMR2.0b on the evidence boxes of the detector-comparison windows (lidar_det_compare prep -> v1_lidarcmp/windows/rec<N>/evidence.parquet) -> hmr2.parquet beside it.
Usage: PYOPENGL_PLATFORM=egl PYTHONPATH=<4D-Humans> python -m scand_hst.window_hmr2 [--gpu 0]"""
import argparse, os
import pandas as pd, torch
from .lidar_det_compare import W, WINDOWS
from .cam_lidar_hmr2 import run_rec
from .sns_hmr2_run import load_model

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=0); a = ap.parse_args(); os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu); model, cfg = load_model(); dev = torch.device("cuda"); model = model.to(dev).eval()
    for rec, _ in WINDOWS:
        ev = pd.read_parquet(W / f"rec{rec}/evidence.parquet"); d = run_rec(rec, model, cfg, dev, pm=ev[["t_ns", "cam_row"]]); d.to_parquet(W / f"rec{rec}/hmr2.parquet"); print(f"rec {rec}: {len(d)} of {len(ev)} boxes", flush=True)
