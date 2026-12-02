"""Shared pieces for the skeletal-keypoint model comparison on the SAME inputs: the 2,683 released SNS boxes (reports/sns_det/refs.csv) on the pixel-matched SCAND bag frames (reports/sns_det/bagframes/<clip>/<step>.jpg).
Every model script writes datasets/scand_stars_aligned/v1_poses/<model>.npz with arrays aligned to the refs.csv row order: kp2d [N,K,2] full-image pixels, score [N,K] (model confidence, NaN if the model gives none), kp3d [N,K,3] (camera-axis metres/units as the model gives them, NaN if none),
detected [N] bool, plus layout (string). Only numpy / csv / cv2 are needed so it runs in every venv.
Layouts: blaze33 (MediaPipe), wholebody133 (RTMW3D; first 17 = COCO), coco17 (YOLO-pose, ViTPose), op25_smpl44 (HMR2 / SMPL joints, OpenPose-25 first)."""
import csv, os
from pathlib import Path
import numpy as np

REPORTS = Path("/home/nail/Noel/social-nav/scand-hst/reports"); OUTD = Path("/home/nail/Noel/social-nav/datasets/scand_stars_aligned/v1_poses")
COCO17 = ["nose", "Leye", "Reye", "Lear", "Rear", "Lsho", "Rsho", "Lelb", "Relb", "Lwri", "Rwri", "Lhip", "Rhip", "Lknee", "Rknee", "Lank", "Rank"]
# index of each COCO17 joint in the layout
MAP = {"blaze33": [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28], "coco17": list(range(17)), "wholebody133": list(range(17)),
       "op25_smpl44": [0, 16, 15, 18, 17, 5, 2, 6, 3, 7, 4, 12, 9, 13, 10, 14, 11]}


SUFFIX = "_vitdet" if os.environ.get("POSE_BOXES") == "vitdet" else ""   # POSE_BOXES=vitdet: boxes from sns_det/refs_vitdet.csv (ViTDet-H matched to the SNS person-frames), outputs saved with this suffix


def load_refs():
    rows = list(csv.DictReader(open(REPORTS / ("sns_det/refs_vitdet.csv" if SUFFIX else "sns_det/refs.csv"))))
    for r in rows:
        for k in ("step", "tid", "person"): r[k] = int(r[k])
        for k in ("x0", "y0", "x1", "y1"): r[k] = float(r[k])
    return rows


def frame_path(clip, step): return REPORTS / f"sns_det/bagframes/{clip}/{step}.jpg"


def save(model, layout, kp2d, score, kp3d, detected, **extra):
    OUTD.mkdir(parents=True, exist_ok=True); np.savez_compressed(OUTD / f"{model}{SUFFIX}.npz", kp2d=kp2d.astype(np.float32), score=score.astype(np.float32), kp3d=kp3d.astype(np.float32), detected=detected, layout=layout, **extra); print("saved", model, int(np.sum(detected)), "of", len(detected), "detected", flush=True)


def blank(n, k): return np.full((n, k, 2), np.nan, np.float32), np.full((n, k), np.nan, np.float32), np.full((n, k, 3), np.nan, np.float32), np.zeros(n, bool)
