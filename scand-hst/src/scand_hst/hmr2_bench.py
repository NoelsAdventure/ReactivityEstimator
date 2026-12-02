"""HMR2.0b fp32 versus fp16 autocast on 500 SNS boxes (ViTDet-H boxes): speed, and the differences in the quantities we store (ground position, body yaw, 2D joints).
Usage (phalp venv): CUDA_VISIBLE_DEVICES=1 PYOPENGL_PLATFORM=egl PYTHONPATH=<4D-Humans> python -m scand_hst.hmr2_bench"""
from scand_hst import paths as _P  # noqa: E402
import time
import cv2, numpy as np, pandas as pd, torch
from hmr2.datasets.vitdet_dataset import ViTDetDataset
from .sns_hmr2_run import load_model, cam_crop_to_full
from .pose_common import load_refs, frame_path

model, cfg = load_model(); dev = torch.device("cuda"); model = model.to(dev).eval(); import os; os.environ["POSE_BOXES"] = "vitdet"
refs = pd.read_csv(str(_P.REPORTS / "sns_det/refs_vitdet.csv")); items = []; N = 500
for (clip, step), g in refs.groupby(["clip", "step"]):
    img = cv2.imread(str(frame_path(clip, step))); ds = ViTDetDataset(cfg, img, g[["x0", "y0", "x1", "y1"]].values.astype(np.float32)); items += [ds[i] for i in range(len(ds))]
    if len(items) >= N: break
items = items[:N]; batches = [torch.utils.data.default_collate(items[i:i + 100]) for i in range(0, N, 100)]


def run(mode):
    outs = []; torch.cuda.synchronize(); t0 = time.time()
    for b in batches:
        b = {a: (v.to(dev) if torch.is_tensor(v) else v) for a, v in b.items()}
        with torch.no_grad():
            if mode == "fp32": o = model(b)
            else:
                with torch.autocast("cuda", dtype=torch.float16): o = model(b)
        isz = b["img_size"].float(); fv = cfg.EXTRA.FOCAL_LENGTH / cfg.MODEL.IMAGE_SIZE * isz.max(); tf = cam_crop_to_full(o["pred_cam"].float(), b["box_center"].float(), b["box_size"].float(), isz, fv); J3 = o["pred_keypoints_3d"].float()
        outs.append((tf.cpu().numpy(), J3.cpu().numpy(), float(fv)))
    torch.cuda.synchronize(); return outs, N / (time.time() - t0)


run("fp32"); a, fa = run("fp32"); b, fb = run("fp16"); print(f"fp32 {fa:.1f} boxes/s, fp16 {fb:.1f} boxes/s ({fb / fa:.1f}x)")
tf0 = np.concatenate([x[0] for x in a]); tf1 = np.concatenate([x[0] for x in b]); J0 = np.concatenate([x[1] for x in a]); J1 = np.concatenate([x[1] for x in b]); sc = 623.3087 / a[0][2]
z0 = sc * tf0[:, 2] + J0[:, 39, 2]; z1 = sc * tf1[:, 2] + J1[:, 39, 2]; x0 = tf0[:, 0] + J0[:, 39, 0]; x1 = tf1[:, 0] + J1[:, 39, 0]
print("depth (m) difference: median", round(float(np.median(np.abs(z0 - z1))), 4), "p90", round(float(np.percentile(np.abs(z0 - z1), 90)), 4), "| relative median", round(float(np.median(np.abs(z0 - z1) / z0)), 4), "| lateral median", round(float(np.median(np.abs(x0 - x1))), 4))
sh = lambda J: (J[:, [2, 9]] if False else None)
idx = [0, 16, 15, 18, 17, 5, 2, 6, 3, 7, 4, 12, 9, 13, 10, 14, 11]; c0, c1 = J0[:, idx], J1[:, idx]; v0 = (c0[:, 6] - c0[:, 5]) + (c0[:, 12] - c0[:, 11]); v1 = (c1[:, 6] - c1[:, 5]) + (c1[:, 12] - c1[:, 11]); y0, y1 = np.arctan2(v0[:, 2], v0[:, 0]), np.arctan2(v1[:, 2], v1[:, 0]); d = np.abs((y0 - y1 + np.pi) % (2 * np.pi) - np.pi)
print("body yaw difference (deg): median", round(float(np.degrees(np.median(d))), 2), "p90", round(float(np.degrees(np.percentile(d, 90))), 2), "| joint 3D difference median (m)", round(float(np.median(np.linalg.norm(c0 - c1, axis=-1))), 4))
