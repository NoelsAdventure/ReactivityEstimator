"""ViTPose+ (HF transformers, usyd-community/vitpose-plus-large, COCO-17 head, 2D) top-down on the SNS boxes (dataset_index 0 = COCO body expert). Usage (phalp venv): python -m scand_hst.pose_run_vitpose [hf_id]"""
import sys
import cv2, numpy as np, torch
from PIL import Image
from transformers import AutoProcessor, VitPoseForPoseEstimation
from .pose_common import load_refs, frame_path, save, blank

if __name__ == "__main__":
    hid = sys.argv[1] if len(sys.argv) > 1 else "usyd-community/vitpose-plus-large"; proc = AutoProcessor.from_pretrained(hid); model = VitPoseForPoseEstimation.from_pretrained(hid).cuda().eval(); refs = load_refs(); kp2d, sc, kp3d, det = blank(len(refs), 17); cache = {}
    for i, r in enumerate(refs):
        k = (r["clip"], r["step"])
        if k not in cache: cache = {k: Image.open(frame_path(*k)).convert("RGB")}
        box = np.array([[r["x0"], r["y0"], r["x1"] - r["x0"], r["y1"] - r["y0"]]], np.float32)   # COCO xywh
        inp = proc(cache[k], boxes=[box], return_tensors="pt"); inp = {a: (b.cuda() if torch.is_tensor(b) else b) for a, b in inp.items()}
        if "plus" in hid: inp["dataset_index"] = torch.tensor([0], device="cuda")
        with torch.no_grad(): out = model(**inp)
        p = proc.post_process_pose_estimation(out, boxes=[box])[0][0]; kp2d[i], sc[i], det[i] = p["keypoints"].cpu().numpy(), p["scores"].cpu().numpy(), True
    save("vitpose_plus_large" if "plus" in hid else "vitpose_" + hid.split("/")[-1].replace("-", "_"), "coco17", kp2d, sc, kp3d, det)
