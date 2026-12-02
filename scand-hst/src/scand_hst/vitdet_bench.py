"""Speed and fidelity of ViTDet-H variants on 40 SNS bag frames (fp32 per image = what produced the SNS comparison; fp16 / bf16 autocast; batch of 4): frames per second, and person boxes (score > 0.8) against the fp32 boxes.
Usage (phalp venv): CUDA_VISIBLE_DEVICES=1 python -m scand_hst.vitdet_bench"""
from scand_hst import paths as _P  # noqa: E402
import time, glob
import cv2, numpy as np, torch
from scipy.optimize import linear_sum_assignment
from detectron2.data import transforms as T
from .sns_det_run import build as build_det
from .sns_det_score import iou_mat

det, _ = build_det("vitdet"); frames = sorted(glob.glob(str(_P.REPORTS / "sns_det/bagframes/*/*.jpg")))[::15][:40]; imgs = [cv2.imread(f) for f in frames]


def prep(img):
    img = img[:, :, ::-1] if det.input_format == 'RGB' else img   # as DefaultPredictor_Lazy
    h, w = img.shape[:2]; im = det.aug(T.AugInput(img)).apply_image(img); return {"image": torch.as_tensor(im.astype("float32").transpose(2, 0, 1)), "height": h, "width": w}


def persons(ins):
    ins = ins["instances"]; k = (ins.pred_classes == 0) & (ins.scores > 0.8); return ins.pred_boxes.tensor[k].cpu().numpy(), ins.scores[k].cpu().numpy()


def run(mode, bs=1):
    out = []; torch.cuda.synchronize(); t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(imgs), bs):
            inp = [prep(im) for im in imgs[i:i + bs]]
            if mode == "fp32": res = det.model(inp)
            else:
                with torch.autocast("cuda", dtype=torch.float16 if mode == "fp16" else torch.bfloat16): res = det.model(inp)
            out += [persons(r) for r in res]
    torch.cuda.synchronize(); return out, len(imgs) / (time.time() - t0)


run("fp32")   # warm-up
base, f32 = run("fp32"); print(f"fp32 per image: {f32:.2f} fps")
for mode, bs in (("fp16", 1), ("bf16", 1), ("fp16", 4), ("fp16", 8)):
    try: o, fps = run(mode, bs)
    except Exception as e: print(mode, bs, "failed:", str(e)[:150]); continue
    ious, miss, extra = [], 0, 0
    for (b0, s0), (b1, s1) in zip(base, o):
        if len(b0) == 0 and len(b1) == 0: continue
        M = iou_mat(b0, b1) if len(b0) and len(b1) else np.zeros((len(b0), len(b1)))
        r, c = linear_sum_assignment(-M) if M.size else ([], [])
        ious += [M[i, j] for i, j in zip(r, c)]; miss += len(b0) - len(r); extra += len(b1) - len(r)
    print(f"{mode} batch {bs}: {fps:.2f} fps ({fps / f32:.1f}x); matched boxes {len(ious)}, median IoU {np.median(ious):.4f}, IoU>0.95 {np.mean(np.array(ious) > .95):.1%}, boxes lost {miss}, boxes added {extra}")
