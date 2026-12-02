"""MediaPipe BlazePose (lite / full / heavy) on the SNS boxes. Same crop rule and landmark post-processing as extract_pose.py (pad 15%), only the .task model differs.
Usage (scand-hst venv): python -m scand_hst.pose_run_blaze lite|full|heavy"""
import sys, urllib.request
import cv2, numpy as np
from . import extract_pose as EP
from .pose_common import load_refs, frame_path, save, blank

if __name__ == "__main__":
    v = sys.argv[1]; path = EP.WS / "scand-hst/models" / f"pose_landmarker_{v}.task"
    if not path.exists(): urllib.request.urlretrieve(f"https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_{v}/float16/latest/pose_landmarker_{v}.task", path)
    EP.MODEL = path; lm, mp = EP.make_landmarker(); refs = load_refs(); kp2d, sc, kp3d, det = blank(len(refs), 33); cache = {}
    for i, r in enumerate(refs):
        k = (r["clip"], r["step"]); im = cache.get(k)
        if im is None: cache = {k: cv2.imread(str(frame_path(*k)))}; im = cache[k]
        o = EP.extract(lm, mp, im, [r["x0"], r["y0"], r["x1"], r["y1"]])
        if o["detected"]: kp2d[i], sc[i], kp3d[i], det[i] = o["kp2d"], o["vis"], o["kp3d"], True
    save(f"blaze_{v}", "blaze33", kp2d, sc, kp3d, det)
