"""HMR2.0b (4D-Humans checkpoint epoch=35-step=1000000.ckpt, SMPL v1.0.0 neutral) on the RELEASED SNS boxes, on the pixel-matched SCAND bag frames (reports/sns_det/bagframes/<clip>/<step>.jpg).
Per box: HMR2's own crop preprocessing (ViTDetDataset), pred_cam -> cam_crop_to_full (4D-Humans formula, copied: renderer.py needs pyrender at import) with its virtual focal f_virt = 5000/256 * max(W,H) = 25000 px at 1280 and principal point at the image centre.
Saved: pred_cam, cam_t_full (camera frame, X right, Y down, Z forward, at f_virt), pelvis joint (SMPL joint index 25+14 = 39 of pred_keypoints_3d, model frame, metres), plus the 2D box.
The conversion to metres at the SCAND focal length and to the robot frame is in sns_pos_compare.py.
Usage: PYOPENGL_PLATFORM=egl PYTHONPATH=<4D-Humans clone> python -m scand_hst.sns_hmr2_run [--gpu 0] [--limit-clip CLIP] [--ckpt PATH --tag _a] -> reports/sns_pos/hmr2_raw[_<clip>].csv"""
import argparse, collections, csv, json, os, typing
import cv2, numpy as np, pandas as pd, torch
from .sns_det_refs import OUT as DET

OUT = DET.parent / "sns_pos"; CK = "~/.cache/4DHumans/logs/train/multiruns/hmr2/0/checkpoints/epoch=35-step=1000000.ckpt"


def cam_crop_to_full(cam_bbox, box_center, box_size, img_size, focal_length):
    """copy of hmr2.utils.renderer.cam_crop_to_full"""
    img_w, img_h = img_size[:, 0], img_size[:, 1]; cx, cy, b = box_center[:, 0], box_center[:, 1], box_size; w_2, h_2 = img_w / 2., img_h / 2.; bs = b * cam_bbox[:, 0] + 1e-9
    tz = 2 * focal_length / bs; tx = (2 * (cx - w_2) / bs) + cam_bbox[:, 1]; ty = (2 * (cy - h_2) / bs) + cam_bbox[:, 2]; return torch.stack([tx, ty, tz], dim=-1)


def load_model(ck=CK):
    from omegaconf.base import ContainerMetadata, Metadata
    from omegaconf.nodes import AnyNode, StringNode, IntegerNode, FloatNode, BooleanNode
    from omegaconf import DictConfig, ListConfig
    allow = [DictConfig, ListConfig, ContainerMetadata, Metadata, AnyNode, StringNode, IntegerNode, FloatNode, BooleanNode, dict, list, tuple, set, int, float, str, bool, collections.defaultdict, collections.OrderedDict, typing.Any]
    with torch.serialization.safe_globals(allow):
        from hmr2.models import load_hmr2
        return load_hmr2(os.path.expanduser(ck))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--limit-clip"); ap.add_argument("--ckpt", default=CK); ap.add_argument("--tag", default=""); a = ap.parse_args(); os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    from hmr2.datasets.vitdet_dataset import ViTDetDataset
    model, cfg = load_model(a.ckpt); dev = torch.device("cuda"); model = model.to(dev).eval(); refs = pd.read_csv(DET / "refs.csv")
    if a.limit_clip: refs = refs[refs["clip"] == a.limit_clip]
    rows = []
    for (clip, step), g in refs.groupby(["clip", "step"]):
        img = cv2.imread(str(DET / "bagframes" / clip / f"{step}.jpg")); boxes = g[["x0", "y0", "x1", "y1"]].values.astype(np.float32)
        dl = torch.utils.data.DataLoader(ViTDetDataset(cfg, img, boxes), batch_size=16, shuffle=False, num_workers=0)
        for batch in dl:
            batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}
            with torch.no_grad(): out = model(batch)
            cam = out["pred_cam"]; bc, bsz, isz = batch["box_center"].float(), batch["box_size"].float(), batch["img_size"].float(); f_virt = cfg.EXTRA.FOCAL_LENGTH / cfg.MODEL.IMAGE_SIZE * isz.max()
            t_full = cam_crop_to_full(cam, bc, bsz, isz, f_virt).cpu().numpy(); pel = out["pred_keypoints_3d"][:, 25 + 14].cpu().numpy(); cam = cam.cpu().numpy()
            for n, pid in enumerate(batch["personid"].cpu().numpy()):
                r = g.iloc[int(pid)]; rows.append(dict(clip=clip, tid=int(r.tid), person=int(r.person), step=int(step), pcam_s=cam[n, 0], pcam_tx=cam[n, 1], pcam_ty=cam[n, 2], tx=t_full[n, 0], ty=t_full[n, 1], tz=t_full[n, 2], f_virt=float(f_virt),
                                                       pel_x=pel[n, 0], pel_y=pel[n, 1], pel_z=pel[n, 2], box_size=float(bsz[n]), img_w=float(isz[n, 0]), img_h=float(isz[n, 1])))
    d = pd.DataFrame(rows); f = OUT / (f"hmr2_raw{a.tag}_{a.limit_clip}.csv" if a.limit_clip else f"hmr2_raw{a.tag}.csv"); d.to_csv(f, index=False); print("wrote", f, len(d)); print(d[["tx", "ty", "tz", "pel_x", "pel_y", "pel_z", "f_virt"]].describe().round(2).to_string())
