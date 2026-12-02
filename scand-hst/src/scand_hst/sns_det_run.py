"""Detector-only runs on the ORIGINAL SNS frames (front_view/<clip>/<start+step>.jpg, BGR, 1280x720, no annotation).
Models (native preprocessing, no tracker):
  vitdet    PHALP detector='vitdet': Cascade Mask R-CNN ViTDet-H (phalp/configs/cascade_mask_rcnn_vitdet_h_75ep.py, weights model_final_f05665.pkl), box score thresh 0.5 on all three cascade stages (PHALP's setting)
  maskrcnn  PHALP detector='maskrcnn': new_baselines/mask_rcnn_regnety_4gf_dds_FPN_400ep_LSJ (model zoo, trained=True), score thresh 0.5, NMS 0.4 (PHALP's setting)
  yolo      our baseline: ultralytics YOLO12m (/home/nail/Documents/TRAN2026/ultralytics/yolo12m.pt), classes=[0], conf=0.25 (as scand_hst/bulk.py), predict() so no ByteTrack box smoothing
PHALP then keeps class person with score > low_th_c = 0.8 (trackers/PHALP.py get_detections); that is applied at scoring time (columns keep every score >= the detector's own threshold).
Usage: python -m scand_hst.sns_det_run MODEL [--gpu 0] [--smoke N]   -> reports/sns_det/pred_<model>.csv and versions_<model>.json"""
import argparse, csv, hashlib, importlib.util, json, sys, time
from pathlib import Path
import cv2, numpy as np, torch
from .sns_det_refs import load, frame_path, OUT

PHALP = Path("/tmp/claude-1000/-home-nail-Noel-social-nav/cd71da39-3218-4062-bf50-b700684631f2/scratchpad/ph/PHALP/phalp")
YOLO_W = "/home/nail/Documents/TRAN2026/ultralytics/yolo12m.pt"


def sha(p, n=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f: h.update(f.read(n))
    return h.hexdigest()[:16]


def load_pred_cls():
    spec = importlib.util.spec_from_file_location("ud2", PHALP / "utils/utils_detectron2.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m.DefaultPredictor_Lazy


def build(model):
    info = {"torch": torch.__version__, "torchvision": __import__("torchvision").__version__, "cuda": torch.version.cuda}
    if model == "yolo":
        from ultralytics import YOLO; import ultralytics; info.update(ultralytics=ultralytics.__version__, weights=YOLO_W, weights_sha256_16MB=sha(YOLO_W), conf=0.25, classes=[0]); m = YOLO(YOLO_W); return m, info
    import detectron2; from detectron2.config import LazyConfig; from detectron2 import model_zoo; P = load_pred_cls(); info["detectron2"] = detectron2.__version__
    if model == "maskrcnn":
        cfg = model_zoo.get_config("new_baselines/mask_rcnn_regnety_4gf_dds_FPN_400ep_LSJ.py", trained=True); cfg.model.roi_heads.box_predictor.test_score_thresh = 0.5; cfg.model.roi_heads.box_predictor.test_nms_thresh = 0.4
        info.update(config="new_baselines/mask_rcnn_regnety_4gf_dds_FPN_400ep_LSJ.py", weights=cfg.train.init_checkpoint, score_thresh=0.5, nms=0.4)
    else:
        cfg = LazyConfig.load(str(PHALP / "configs/cascade_mask_rcnn_vitdet_h_75ep.py")); cfg.train.init_checkpoint = "https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl"
        for i in range(3): cfg.model.roi_heads.box_predictors[i].test_score_thresh = 0.5
        info.update(config="phalp/configs/cascade_mask_rcnn_vitdet_h_75ep.py", weights=cfg.train.init_checkpoint, score_thresh=0.5)
    return P(cfg), info


def detect(model, det, img):
    if model == "yolo":
        r = det.predict(img, classes=[0], conf=0.25, verbose=False, device=0)[0]; return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
    ins = det(img)["instances"]; ins = ins[ins.pred_classes == 0]; return ins.pred_boxes.tensor.cpu().numpy(), ins.scores.cpu().numpy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("model", choices=["vitdet", "maskrcnn", "yolo"]); ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--smoke", type=int, default=0); ap.add_argument("--source", choices=["sns", "bag"], default="sns"); a = ap.parse_args()
    import os; os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    det, info = build(a.model); (OUT).mkdir(parents=True, exist_ok=True)
    frames = sorted({(r["clip"], r["step"]) for r in load()}); frames = frames[::max(1, len(frames) // a.smoke)][:a.smoke] if a.smoke else frames
    sfx = "_bag" if a.source == "bag" else ""; out = OUT / (f"smoke_{a.model}{sfx}.csv" if a.smoke else f"pred_{a.model}{sfx}.csv"); t0 = time.time(); n = 0
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["clip", "step", "x0", "y0", "x1", "y1", "score"])
        for clip, step in frames:
            img = cv2.imread(str(OUT / "bagframes" / clip / f"{step}.jpg") if a.source == "bag" else str(frame_path(clip, step))); b, s = detect(a.model, det, img); n += 1
            for bb, ss in zip(b, s): w.writerow([clip, step, *[f"{v:.2f}" for v in bb], f"{ss:.4f}"])
    info.update(frames=n, seconds=round(time.time() - t0, 1), gpu_mem_mb_peak=round(torch.cuda.max_memory_allocated() / 2**20), device=torch.cuda.get_device_name(0)); (OUT / f"versions_{a.model}{sfx}{'_smoke' if a.smoke else ''}.json").write_text(json.dumps(info, indent=1, default=str)); print(a.model, info)
