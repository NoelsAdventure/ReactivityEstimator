"""Do visual cues (HMR2 3D body pose) help frozen Multi-Transmotion forecasting? Identical windows, several input modes.

Modes (all use the same windows, same neighbours, same frozen pretrained weights):
  traj_only        trajectory tokens only; all 39 pose joint tokens present as zeros (the Task-1 input path)
  zeros17          the 17 joint tokens we can fill, but values zero -> isolates token-count effects from pose content
  pose_local       17 joints, HMR2 mid-hip-relative offsets (root-relative articulation + orientation), centred per joint
                   on its last observed frame (official convention)
  pose_global      17 joints, pelvis position added (joint motion includes body translation)
  pose_local_shuf / pose_global_shuf   pose taken from another window with the same neighbour count (control: aligned
                   content vs. any pose); global_shuf keeps the window's own translation, shuffled articulation
The unified frame/units of the 3D pose are not documented in the paper, so both local and global variants are tested.
Outputs: <dir>/pose_eval/<mode>.npz (per-window errors), latents_<mode>.npz for test windows (target person, after the
social transformer; `last_obs` = token at the last observed frame, `obs_mean` = mean over observed frames).
Run: CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python -m scand_hst.mt.eval_pose
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from scand_hst.mt.build_windows_vit import OUT_DEFAULT, UID
from scand_hst.mt.eval_frozen import OBS_F, PRED_F, cv_pred, errors
from scand_hst.mt.load_model import load
from scand_hst.mt.model_ext import J_UNI, TOK, forward_ext

MODES = ["traj_only", "zeros17", "pose_local", "pose_global", "pose_local_shuf", "pose_global_shuf", "global_rigid", "pelvis_global", "pelvis_local"]
GLOBAL = ("pose_global", "pose_global_shuf", "global_rigid", "pelvis_global")
USES_POSE = ("pose_local", "pose_local_shuf", "pose_global", "pose_global_shuf", "global_rigid", "pelvis_global", "pelvis_local")


def build_input(tgt_obs, nb_obs, pose_t, pose_nb, mode, perm, uids=None):
    """tgt_obs [B,10,2]; nb_obs [B,k,10,2]; pose_t [B,10,17,3]; pose_nb [B,k,10,17,3] (local offsets, z up)."""
    B, k = nb_obs.shape[:2]
    origin = tgt_obs[:, OBS_F - 1]
    pos = np.concatenate([tgt_obs[:, None], nb_obs], 1)  # [B,1+k,10,2] odom
    pl = np.concatenate([pose_t[:, None], pose_nb], 1)  # [B,1+k,10,17,3]
    if mode.endswith("_shuf"):
        pl = pl[perm]
    x = np.zeros((B, OBS_F, (1 + k) * TOK, 4), np.float32)
    for n in range(1 + k):
        x[:, :, n * TOK, :2] = pos[:, n] - origin[:, None]  # trajectory token centred on the target's last observed position
        if mode in USES_POSE:
            j = pl[:, n].copy()  # [B,10,17,3]
            if mode in ("global_rigid", "pelvis_global", "pelvis_local"):
                j[:] = 0.0  # no articulation: every joint sits at the pelvis (rigid body)
            if mode in GLOBAL:
                j[..., :2] += pos[:, n][:, :, None, :]
            j = j - j[:, OBS_F - 1:OBS_F]  # centre each joint on its own last observed frame
            for q, u in enumerate(UID):
                if uids is None or u in uids:
                    x[:, :, n * TOK + 3 + u, :3] = j[:, :, q]
    return x, origin


def joint_mask_for(mode, uids=None):
    m = torch.zeros(J_UNI, dtype=torch.bool)
    if mode == "traj_only":
        m[:] = True
    elif mode.startswith("pelvis"):
        m[0] = True  # unified id 0 only
    else:
        m[list(UID if uids is None else uids)] = True
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(OUT_DEFAULT))
    ap.add_argument("--modes", nargs="*", default=MODES)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    d = Path(a.dir); (d / "pose_eval").mkdir(exist_ok=True)
    dev = "cuda:0"
    model, _, info = load("pretrain", dev)
    z = np.load(d / "windows.npz")
    tgt, nb, pt, pnb, split = z["target"], z["nb_obs"], z["pose_t"], z["pose_nb"], z["split"]
    W = a.limit or len(tgt)
    k_of = (~np.isnan(nb[:, :, 0, 0])).sum(1)
    rng = np.random.default_rng(0)
    for mode in a.modes:
        res = {m: np.zeros((W, PRED_F), np.float32) for m in ("oracle_err_t", "mean_err_t", "cv_err_t")}
        res.update({m: np.zeros(W, np.float32) for m in ("oracle_ade", "oracle_fde")})
        lat = {f: np.zeros((W, 128), np.float32) for f in ("last_obs", "obs_mean")}
        jm = joint_mask_for(mode)
        t_lat, n_lat = 0.0, 0
        for k in range(nb.shape[1] + 1):
            idx = np.where(k_of[:W] == k)[0]
            bs = {0: 256, 1: 128, 2: 64, 3: 48, 4: 32, 5: 24}[k]
            for s in range(0, len(idx), bs):
                ii = idx[s:s + bs]
                perm = rng.permutation(len(ii))
                x, origin = build_input(tgt[ii, :OBS_F], nb[ii, :k], pt[ii], pnb[ii, :k], mode, perm)
                xt = torch.from_numpy(x).to(dev); pm = torch.zeros(len(ii), 1 + k, device=dev)
                torch.cuda.synchronize(); t0 = time.perf_counter()
                with torch.no_grad():
                    out, feats = forward_ext(model, xt, pm, jm, return_feat=True)
                torch.cuda.synchronize(); t_lat += time.perf_counter() - t0; n_lat += len(ii)
                ph = out[:, :, -PRED_F:].permute(1, 0, 2, 3).float().cpu().numpy()
                e = errors(ph, tgt[ii, OBS_F:], origin)
                for m in ("oracle_ade", "oracle_fde", "oracle_err_t", "mean_err_t"):
                    res[m][ii] = e[m]
                gt_c = tgt[ii, OBS_F:] - origin[:, None]
                res["cv_err_t"][ii] = np.linalg.norm(cv_pred(tgt[ii, :OBS_F]) - origin[:, None] - gt_c, axis=-1)
                for f in lat:
                    lat[f][ii] = feats[f].float().cpu().numpy()
        np.savez_compressed(d / "pose_eval" / f"{mode}.npz", rec=z["rec"][:W], track=z["track"][:W], split=split[:W], k=k_of[:W], **res)
        te = np.where(split[:W] == "test")[0]
        np.savez_compressed(d / "pose_eval" / f"latents_{mode}.npz", idx=te, **{f: v[te] for f, v in lat.items()})
        t = split[:W] == "test"
        print(f"{mode:18s} test oracle minADE {res['oracle_ade'][t].mean():.3f} FDE {res['oracle_fde'][t].mean():.3f} | mean-of-20 ADE {res['mean_err_t'][t].mean():.3f} | CV {res['cv_err_t'][t].mean():.3f} | {1000*t_lat/n_lat:.2f} ms/win", flush=True)
    (d / "pose_eval" / "meta.json").write_text(json.dumps({"windows": int(W), "modes": a.modes, "ckpt": info, "uid": UID}, indent=1))


if __name__ == "__main__":
    main()
