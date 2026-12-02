"""HMR2.0b (4D-Humans) as a 3D skeleton / orientation model on the SNS boxes. Saves the 44 model joints (OpenPCDet-style op25 first, camera axes, metres, model frame = person-centred), their full-image 2D projection (model joints + cam_t_full, f_virt = 25000 px, principal point at the image centre),
and SMPL rotations: global_orient (3x3) and the world rotation of the head joint (kinematic chain pelvis -> spine1 -> spine2 -> spine3 -> neck -> head) so head / body facing can be read from the SMPL model as well as from the joints.
Usage (phalp venv): PYOPENGL_PLATFORM=egl PYTHONPATH=<4D-Humans> python -m scand_hst.pose_run_hmr2"""
import os
import cv2, numpy as np, torch
from .pose_common import load_refs, frame_path, save, blank
from .sns_hmr2_run import load_model, cam_crop_to_full

if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0"); from hmr2.datasets.vitdet_dataset import ViTDetDataset
    model, cfg = load_model(); dev = torch.device("cuda"); model = model.to(dev).eval(); refs = load_refs(); n = len(refs); kp2d, sc, kp3d, det = blank(n, 44); go = np.full((n, 3, 3), np.nan, np.float32); hr = np.full((n, 3, 3), np.nan, np.float32); tz = np.full((n, 3), np.nan, np.float32)
    byfr = {}
    for i, r in enumerate(refs): byfr.setdefault((r["clip"], r["step"]), []).append(i)
    for (clip, step), idx in byfr.items():
        img = cv2.imread(str(frame_path(clip, step))); boxes = np.array([[refs[i]["x0"], refs[i]["y0"], refs[i]["x1"], refs[i]["y1"]] for i in idx], np.float32); H, W = img.shape[:2]
        for batch in torch.utils.data.DataLoader(ViTDetDataset(cfg, img, boxes), batch_size=16, shuffle=False, num_workers=0):
            batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}
            with torch.no_grad(): o = model(batch)
            isz = batch["img_size"].float(); fv = cfg.EXTRA.FOCAL_LENGTH / cfg.MODEL.IMAGE_SIZE * isz.max(); t = cam_crop_to_full(o["pred_cam"], batch["box_center"].float(), batch["box_size"].float(), isz, fv)
            J = o["pred_keypoints_3d"]; P = J + t[:, None, :]; uv = torch.stack([fv * P[..., 0] / P[..., 2] + W / 2, fv * P[..., 1] / P[..., 2] + H / 2], -1)
            R = o["pred_smpl_params"]["global_orient"][:, 0]; bp = o["pred_smpl_params"]["body_pose"]; Rh = R @ bp[:, 2] @ bp[:, 5] @ bp[:, 8] @ bp[:, 11] @ bp[:, 14]   # joints 3,6,9,12,15 are body_pose indices 2,5,8,11,14
            for m_, pid in enumerate(batch["personid"].cpu().numpy()):
                i = idx[int(pid)]; kp2d[i] = uv[m_].cpu().numpy(); kp3d[i] = J[m_].cpu().numpy(); det[i] = True; go[i] = R[m_].cpu().numpy(); hr[i] = Rh[m_].cpu().numpy(); tz[i] = t[m_].cpu().numpy()
    sc[:] = 1.0; save("hmr2_0b", "op25_smpl44", kp2d, sc, kp3d, det, global_orient=go, head_rot=hr, cam_t_full=tz)
