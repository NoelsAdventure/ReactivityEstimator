"""YOLO11x-pose (ultralytics, COCO-17, 2D) on a padded crop of each SNS box; the detection with the best IoU to the SNS box is kept (the model does its own person detection inside the crop).
Usage (phalp venv): python -m scand_hst.pose_run_yolo"""
import cv2, numpy as np
from ultralytics import YOLO
from .pose_common import load_refs, frame_path, save, blank

if __name__ == "__main__":
    m = YOLO("yolo11x-pose.pt"); refs = load_refs(); kp2d, sc, kp3d, det = blank(len(refs), 17); cache = {}
    for i, r in enumerate(refs):
        k = (r["clip"], r["step"])
        if k not in cache: cache = {k: cv2.imread(str(frame_path(*k)))}
        im = cache[k]; H, W = im.shape[:2]; w, h = r["x1"] - r["x0"], r["y1"] - r["y0"]; x0, y0, x1, y1 = max(0, int(r["x0"] - .15 * w)), max(0, int(r["y0"] - .15 * h)), min(W, int(r["x1"] + .15 * w)), min(H, int(r["y1"] + .15 * h))
        res = m.predict(im[y0:y1, x0:x1], verbose=False, device=0, conf=0.1)[0]
        if res.boxes is None or len(res.boxes) == 0: continue
        b = res.boxes.xyxy.cpu().numpy() + np.array([x0, y0, x0, y0]); ix0 = np.maximum(b[:, 0], r["x0"]); iy0 = np.maximum(b[:, 1], r["y0"]); ix1 = np.minimum(b[:, 2], r["x1"]); iy1 = np.minimum(b[:, 3], r["y1"])
        inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None); iou = inter / ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) + w * h - inter); j = int(np.argmax(iou))
        if iou[j] < 0.3: continue
        k_ = res.keypoints; kp2d[i] = k_.xy[j].cpu().numpy() + np.array([x0, y0]); sc[i] = k_.conf[j].cpu().numpy(); det[i] = True
    save("yolo11x_pose", "coco17", kp2d, sc, kp3d, det)
