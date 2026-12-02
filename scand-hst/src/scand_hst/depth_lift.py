"""Stage 1.2: lift person boxes to robot-frame (x forward, y left) positions with monocular METRIC depth.

Depth Anything V2 metric (indoor / outdoor checkpoints). Camera intrinsics are the ESTIMATED f, cx from calib.py
(the bags record none); camera pitch/yaw/offset relative to the robot are ignored, so this is an approximation.
Validated against the released SNS robot-frame positions (reports/depth_lift_eval.json) before use for matching.

Usage: python -m scand_hst.depth_lift eval-sns [--clips-per-frame 3]
"""

import argparse
import glob
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

WS = Path(__file__).resolve().parents[3]
SNS = WS / "datasets" / "socialnav_sub" / "data"
CAL = json.loads((WS / "scand-hst" / "reports" / "camera_calibration.json").read_text())["params"]
MODELS = {"outdoor": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
          "indoor": "depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf"}


class Depth:
    def __init__(self, kind, device="cuda"):
        self.proc = AutoImageProcessor.from_pretrained(MODELS[kind])
        self.model = AutoModelForDepthEstimation.from_pretrained(MODELS[kind]).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, image_bgr):
        img = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        inp = self.proc(images=img, return_tensors="pt").to(self.device)
        out = self.model(**inp).predicted_depth
        d = torch.nn.functional.interpolate(out[:, None], size=image_bgr.shape[:2], mode="bicubic", align_corners=False)
        return d[0, 0].float().cpu().numpy()


def lift(depth, box):
    """Median depth over the central torso region of the box -> (x_fwd, y_left) metres; None if unusable."""
    x0, y0, x1, y1 = [int(v) for v in box]
    h, w = y1 - y0, x1 - x0
    ry0, ry1 = y0 + int(0.25 * h), y0 + int(0.65 * h)
    rx0, rx1 = x0 + int(0.3 * w), x1 - int(0.3 * w)
    patch = depth[max(0, ry0):ry1, max(0, rx0):max(rx0 + 1, rx1)]
    if patch.size == 0:
        return None
    z = float(np.median(patch))
    u = (x0 + x1) / 2
    return z, -(u - CAL["cx"]) * z / CAL["f"]


def ground_plane(box):
    """Position from the box foot point with the ESTIMATED ground-plane camera model (inverse of calib.project)."""
    v = box[3]
    if v <= CAL["cy"] + 1:
        return None
    x = CAL["f"] * CAL["camera_height_m"] / (v - CAL["cy"])
    return x, -((box[0] + box[2]) / 2 - CAL["cx"]) * x / CAL["f"]


def eval_sns(kinds=("outdoor", "indoor"), timesteps=(0, 4, 9)):
    items = []
    for f in sorted(glob.glob(str(SNS / "prompts" / "*" / "*_localized_obj_coords.json"))):
        clip = Path(f).parent.name
        j = json.loads(Path(f).read_text())
        start = int(clip.split("_")[-1])
        lab = j["tracking_id_to_annotated_label_id"]
        for tid, tr in j["track_id_to_object_trajectory"].items():
            if tid not in lab:
                continue
            for s in tr:
                if s["timestep"] in timesteps:
                    items.append((clip, start + s["timestep"], s["bbox"], (float(s["center_x"]), float(s["center_y"]))))
    by_frame = {}
    for it in items:
        by_frame.setdefault((it[0], it[1]), []).append(it)
    res = {}
    for kind in kinds:
        d = Depth(kind)
        errs = []
        for (clip, fr), its in by_frame.items():
            depth = d(cv2.imread(str(SNS / "front_view" / clip / f"{fr}.jpg")))
            for _, _, box, gt in its:
                p = lift(depth, box)
                if p is not None and 1.5 < gt[0] < 25:
                    errs.append((clip.split("_")[0], gt[0], p[0] - gt[0], p[1] - gt[1]))
        e = np.array([(a[1], a[2], a[3]) for a in errs])
        res[kind] = summarize(e)
        del d
        torch.cuda.empty_cache()
    gp = []
    for _, _, box, gt in items:
        p = ground_plane(box)
        if p is not None and 1.5 < gt[0] < 25:
            gp.append((gt[0], p[0] - gt[0], p[1] - gt[1]))
    res["ground_plane_model"] = summarize(np.array(gp))
    out = WS / "scand-hst" / "reports" / "depth_lift_eval.json"
    out.write_text(json.dumps({"n_frames": len(by_frame), "timesteps": list(timesteps), "results": res}, indent=1))
    return res


def summarize(e):
    d = np.hypot(e[:, 1], e[:, 2])
    rel = np.abs(e[:, 1]) / e[:, 0]
    return {"n": int(len(e)), "euclid_median_m": float(np.median(d)), "euclid_p90_m": float(np.percentile(d, 90)),
            "x_median_abs_m": float(np.median(np.abs(e[:, 1]))), "y_median_abs_m": float(np.median(np.abs(e[:, 2]))),
            "x_median_signed_m": float(np.median(e[:, 1])), "x_rel_median": float(np.median(rel))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["eval-sns"])
    ap.parse_args()
    print(json.dumps(eval_sns(), indent=1))
