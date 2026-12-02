"""LiDAR-independent evaluation set for comparing LiDAR detectors as the reference for camera position methods.
For each recording with camera detections: up to N_FRAMES camera frames drawn at random (seed 0) among frames with >= 1 YOLO12m box of height >= 80 px; ALL such boxes of the frame are kept (no LiDAR detector decides which frames or boxes are used).
Output datasets/scand_stars_aligned/v1_lidarcmp/boxes.parquet (rec, frame, t_ns, cam_row, track, box, foot point, truncated_bottom, conf) and frames.parquet (rec, frame, t_ns).
Usage: python -m scand_hst.lidar_eval_set [N_FRAMES=100]"""
import sys
import numpy as np, pandas as pd
from . import unify_assoc as A

OUT = A.UNI.parent / "v1_lidarcmp"


def main(n=100):
    OUT.mkdir(exist_ok=True); rng = np.random.default_rng(0); boxes, frames = [], []
    for p in sorted(A.BULK.glob("rec*/camera_people.parquet")):
        rec = int(p.parent.name[3:]); c = pd.read_parquet(p)
        if "y1" not in c or not len(c): continue
        c["cam_row"] = np.arange(len(c)); c = c[(c.y1 - c.y0) >= 80]
        if not len(c): continue
        fr = np.sort(c.frame.unique()); pick = rng.choice(fr, min(n, len(fr)), replace=False); s = c[c.frame.isin(pick)].copy(); s["rec"] = rec; boxes.append(s)
    b = pd.concat(boxes, ignore_index=True); b.to_parquet(OUT / "boxes.parquet"); f = b.groupby(["rec", "frame"]).t_ns.first().reset_index(); f.to_parquet(OUT / "frames.parquet")
    print("recordings", b.rec.nunique(), "frames", len(f), "boxes", len(b), "bottom visible", int((~b.truncated_bottom).sum()))


if __name__ == "__main__": main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)
