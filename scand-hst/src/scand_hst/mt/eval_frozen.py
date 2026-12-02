"""Frozen Multi-Transmotion trajectory evaluation on SCAND LiDAR windows (no weight updates).

Input tensors follow the official `batch_process_coords_eval`: [B, 10, N*81, 4] with token 0 of each person = traj xy
centred at the TARGET's last observed position (all people share that origin). Every other token (boxes, 3D/2D pose)
is zero = the official NaN->0 missing-modality path. Windows are batched by their exact people count (1+k neighbours,
k = 0..5), so no padded persons are ever fed to the model (the official float padding mask is additive, not -inf).
Only observation arrays are passed to the model; the future (`target[:, 10:]`) is used only for scoring.

Outputs (under --out): metrics_<model>.npz (per-window error arrays, all windows), pred_<model>_<split>.npz (test preds).
Run: CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python -m scand_hst.mt.eval_frozen --model pretrain
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from scand_hst.mt.load_model import load

ROOT = Path(__file__).resolve().parents[3]
import os
OUT = Path(os.environ.get("MT_DIR", ROOT.parent / "datasets" / "scand_stars_aligned" / "v1_mt"))
OBS_F, PRED_F, DT, J, K_IN = 10, 20, 0.2, 81, 4


def make_input(target_obs: np.ndarray, nb_obs: np.ndarray):
    """target_obs [B,10,2], nb_obs [B,k,10,2] (all finite, no padding) -> x [B,10,(1+k)*81,4], origin [B,2]."""
    B, k = nb_obs.shape[0], nb_obs.shape[1]
    origin = target_obs[:, OBS_F - 1]  # target last observed position (odom)
    people = np.concatenate([target_obs[:, None], nb_obs], 1) - origin[:, None, None, :]  # [B,1+k,10,2]
    x = np.zeros((B, OBS_F, (1 + k) * J, K_IN), np.float32)
    for n in range(1 + k):
        x[:, :, n * J, :2] = people[:, n]
    return x, origin


def predict(model, which, x, device):
    xt = torch.from_numpy(x).to(device)
    B, N = x.shape[0], x.shape[2] // J
    pm = torch.zeros(B, N, device=device)  # nobody padded
    with torch.no_grad():
        out = model(xt, pm) if which == "ft_nba" else model(xt, pm, applymask=False)
    return out[0][:, :, -PRED_F:].permute(1, 0, 2, 3).float().cpu().numpy()  # [B,K,20,2], centred frame


def cv_pred(target_obs):
    p = target_obs
    v = (p[:, OBS_F - 1] - p[:, OBS_F - 5]) / (4 * DT)  # last 0.8 s
    t = (np.arange(1, PRED_F + 1) * DT)[None, :, None]
    return p[:, OBS_F - 1][:, None] + v[:, None] * t


def errors(pred_hyp, gt, origin):
    """pred_hyp [B,K,20,2] centred; gt [B,20,2] odom. Returns dict of per-window arrays."""
    gt_c = gt - origin[:, None]
    d = np.linalg.norm(pred_hyp - gt_c[:, None], axis=-1)  # [B,K,20]
    ade_k = d.mean(-1)
    best = ade_k.argmin(1)
    r = np.arange(len(d))
    return {
        "oracle_ade": ade_k.min(1), "oracle_fde": d[:, :, -1].min(1),  # official definition (independent mins)
        "oracle_err_t": d[r, best],  # per-horizon error of the best-ADE hypothesis
        "mean_err_t": np.linalg.norm(pred_hyp.mean(1) - gt_c, axis=-1),  # mean-of-K single prediction
        "head0_err_t": d[:, 0],
        "median_err_t": np.linalg.norm(np.median(pred_hyp, 1) - gt_c, axis=-1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["pretrain", "ft_nba"], default="pretrain")
    ap.add_argument("--windows", default=str(OUT / "windows.npz"))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N windows")
    ap.add_argument("--bs", type=int, default=0)
    a = ap.parse_args()
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    model, cfg, info = load(a.model, dev)
    print(info, flush=True)
    z = np.load(a.windows)
    tgt, nb, split = z["target"], z["nb_obs"], z["split"]
    W = len(tgt) if not a.limit else a.limit
    k_of = (~np.isnan(nb[:, :, 0, 0])).sum(1)  # neighbours are packed first (nearest first)
    res = {m: np.zeros((W, PRED_F), np.float32) for m in ("oracle_err_t", "mean_err_t", "head0_err_t", "median_err_t", "cv_err_t", "zv_err_t")}
    res.update({m: np.zeros(W, np.float32) for m in ("oracle_ade", "oracle_fde")})
    pred_test = np.zeros((W, 20, PRED_F, 2), np.float16)
    lat, n_lat = 0.0, 0
    for k in range(nb.shape[1] + 1):
        idx = np.where(k_of[:W] == k)[0]
        bs = a.bs or {0: 256, 1: 128, 2: 64, 3: 32, 4: 24, 5: 16}[k]
        for s in range(0, len(idx), bs):
            ii = idx[s:s + bs]
            x, origin = make_input(tgt[ii, :OBS_F], nb[ii, :k])
            if dev != "cpu":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            ph = predict(model, a.model, x, dev)
            if dev != "cpu":
                torch.cuda.synchronize()
            lat += time.perf_counter() - t0; n_lat += len(ii)
            gt = tgt[ii, OBS_F:]
            e = errors(ph, gt, origin)
            for m, v in e.items():
                res[m][ii] = v
            gt_c = gt - origin[:, None]
            res["cv_err_t"][ii] = np.linalg.norm(cv_pred(tgt[ii, :OBS_F]) - origin[:, None] - gt_c, axis=-1)
            res["zv_err_t"][ii] = np.linalg.norm(gt_c, axis=-1)
            pred_test[ii] = ph.astype(np.float16)
        print(f"k={k}: {len(idx)} windows", flush=True)
    np.savez_compressed(Path(a.out) / f"metrics_{a.model}.npz", rec=z["rec"][:W], track=z["track"][:W], split=split[:W], k=k_of[:W], **res)
    te = split[:W] == "test"
    np.savez_compressed(Path(a.out) / f"pred_{a.model}_test.npz", idx=np.where(te)[0], pred=pred_test[te])
    meta = {"model": a.model, "device": dev, "gpu": torch.cuda.get_device_name(0) if dev != "cpu" else "cpu", "torch": torch.__version__,
            "hypotheses": 20, "latency_ms_per_window": 1000 * lat / n_lat, "windows": int(W), "ckpt_info": info}
    (Path(a.out) / f"eval_meta_{a.model}.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))
    for sp in ("test", "dev", "train"):
        m = split[:W] == sp
        if m.any():
            print(sp, m.sum(), "oracle minADE20 %.3f minFDE20 %.3f | mean-of-20 ADE %.3f FDE %.3f | CV ADE %.3f FDE %.3f" % (
                res["oracle_ade"][m].mean(), res["oracle_fde"][m].mean(), res["mean_err_t"][m].mean(), res["mean_err_t"][m][:, -1].mean(),
                res["cv_err_t"][m].mean(), res["cv_err_t"][m][:, -1].mean()))


if __name__ == "__main__":
    main()
