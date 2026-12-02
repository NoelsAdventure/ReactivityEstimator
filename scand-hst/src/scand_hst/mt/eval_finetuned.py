"""Evaluate fine-tuned checkpoints (best-validation) on the held-out TEST windows (identical windows for every model).

Metrics per window (official definitions, metres, K=20 hypotheses): minADE20 = min_k mean_t err, minFDE20 = min_k err_T (independent
min); also the per-horizon error of the best-ADE hypothesis (oracle), the mean-of-20 prediction (single-prediction proxy) and the
constant-velocity baseline (last 0.8 s). Pose models are additionally scored with test-time controls: shuffled pose (pose of another
window with the same neighbour count), zeroed pose, and (global model) rigid translation-only pose.
Outputs: datasets/scand_stars_aligned/v1_mt_vit/ft_eval/<tag>__<input>.npz and pred_<tag>.npz (test predictions, float16).
Run: CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python -m scand_hst.mt.eval_finetuned [--tags traj_only_s0 pose_local_s0 ...]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from scand_hst.mt.build_windows_vit import OUT_DEFAULT
from scand_hst.mt.eval_frozen import OBS_F, PRED_F, cv_pred, errors
from scand_hst.mt.eval_pose import build_input, joint_mask_for
from scand_hst.mt.finetune import BS, CKPT_ROOT, JOINTS, load_windows, make_model, run_model

CONTROLS = {"traj_only": ["traj_only"], "pose_local": ["pose_local", "pose_local_shuf", "zeros17"],
            "pose_global": ["pose_global", "pose_global_shuf", "global_rigid", "zeros17"]}


def eval_one(model, train_mode, input_mode, d, dev, seed=0, keep_pred=False):
    jm = None if train_mode == "traj_only" else joint_mask_for("pose_local", JOINTS)
    n = len(d["target"])
    res = {m: np.zeros((n, PRED_F), np.float32) for m in ("oracle_err_t", "mean_err_t", "cv_err_t")}
    res.update({m: np.zeros(n, np.float32) for m in ("oracle_ade", "oracle_fde")})
    pred = np.zeros((n, 20, PRED_F, 2), np.float16) if keep_pred else None
    rng = np.random.default_rng(seed)
    t_sum, n_t = 0.0, 0
    model.eval()
    for k in range(6):
        idx = np.where(d["k"] == k)[0]
        for s in range(0, len(idx), BS[k]):
            ii = idx[s:s + BS[k]]
            perm = rng.permutation(len(ii))
            x, origin = build_input(d["target"][ii, :OBS_F], d["nb_obs"][ii, :k], d["pose_t"][ii], d["pose_nb"][ii, :k], input_mode, perm, uids=JOINTS)
            xt = torch.from_numpy(x).to(dev); pm = torch.zeros(len(ii), 1 + k, device=dev)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            with torch.no_grad():
                out = run_model(model, train_mode, xt, pm, jm)
            torch.cuda.synchronize(); t_sum += time.perf_counter() - t0; n_t += len(ii)
            ph = out[:, :, -PRED_F:].permute(1, 0, 2, 3).float().cpu().numpy()
            e = errors(ph, d["target"][ii, OBS_F:], origin)
            for m in ("oracle_ade", "oracle_fde", "oracle_err_t", "mean_err_t"):
                res[m][ii] = e[m]
            gt_c = d["target"][ii, OBS_F:] - origin[:, None]
            res["cv_err_t"][ii] = np.linalg.norm(cv_pred(d["target"][ii, :OBS_F]) - origin[:, None] - gt_c, axis=-1)
            if keep_pred:
                pred[ii] = ph.astype(np.float16)
    return res, pred, 1000 * t_sum / n_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="*", default=None)
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    dev = "cuda:0"
    tags = a.tags or sorted(p.name for p in CKPT_ROOT.iterdir() if (p / "best.pt").exists())
    d = load_windows(OUT_DEFAULT / "windows.npz", a.split)
    out = OUT_DEFAULT / "ft_eval"; out.mkdir(exist_ok=True)
    meta = {}
    for tag in tags:
        mode = tag.rsplit("_s", 1)[0].replace("_scratch", "")
        ck = torch.load(CKPT_ROOT / tag / "best.pt", map_location="cpu", weights_only=False)  # our own file, written by finetune.py
        model = make_model(mode, dev)
        model.load_state_dict(ck["model"], strict=True)
        for inp in CONTROLS[mode]:
            res, pred, ms = eval_one(model, mode, inp, d, dev, keep_pred=(inp == mode))
            np.savez_compressed(out / f"{a.split}_{tag}__{inp}.npz", rec=d["rec"], track=d["track"], k=d["k"], **res)
            if pred is not None:
                np.savez_compressed(out / f"{a.split}_pred_{tag}.npz", pred=pred)
            print(f"{tag:16s} input={inp:16s} best_epoch={ck['epoch']:2d} {a.split} minADE20 {res['oracle_ade'].mean():.4f} minFDE20 {res['oracle_fde'].mean():.4f} | mean20 ADE {res['mean_err_t'].mean():.3f} | CV ADE {res['cv_err_t'].mean():.3f} | {ms:.2f} ms/win", flush=True)
            meta[f"{tag}__{inp}"] = {"best_epoch": int(ck["epoch"]), "val_minADE20": ck.get("val_minADE20"), "latency_ms_per_window": ms}
    (out / f"{a.split}_meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
