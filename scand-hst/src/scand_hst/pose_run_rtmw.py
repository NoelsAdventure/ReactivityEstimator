"""RTMW3D-x (rtmlib, onnxruntime) on the SNS boxes. Usage (rtmw venv): python -m scand_hst.pose_run_rtmw"""
import cv2, numpy as np
from . import extract_rtmw as ER
from .pose_common import load_refs, frame_path, save, blank

if __name__ == "__main__":
    m = ER.make_model("cuda"); refs = load_refs(); kp2d, sc, kp3d, det = blank(len(refs), 133); cache = {}
    for i, r in enumerate(refs):
        k = (r["clip"], r["step"])
        if k not in cache: cache = {k: cv2.imread(str(frame_path(*k)))}
        a, s, b = ER.extract(m, cache[k], [r["x0"], r["y0"], r["x1"], r["y1"]]); kp2d[i], sc[i], kp3d[i], det[i] = a, s, b, True
    save("rtmw3d_x", "wholebody133", kp2d, sc, kp3d, det)
