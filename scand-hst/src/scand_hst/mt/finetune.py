"""Fine-tune Multi-Transmotion for trajectory prediction on our train recordings (paper/repo protocol, ft_NBA recipe).

Recipe (ft_NBA/configs + train.py): init from final_pre_train_ckpt; Adam lr 1e-4, 25 epochs, lr x0.1 from epoch 20
(epoch // (0.8*epochs)), grad-clip 1.0; loss = 100 * mean over windows of min_k mean_t ||pred_k - gt|| (winner-takes-all
ADE over the 20 heads, FT_Traj_MSE_LOSS_MULTI_MODAL_UNIMOTION); no random masking; checkpoint = best validation minADE20
(validation = dev recordings, same windows every epoch). Pose models use the SAME trajectory-only loss (no pose aux loss).
Modes: traj_only (ft_NBA class: trajectory tokens only) | pose_local | pose_global (full class, 14 verified 3D joints, see JOINTS).
Batches are grouped by neighbour count (no padded persons). Train windows: dense stride (v1_mt_vit_train_dense), train
recordings only.
Run: CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python -m scand_hst.mt.finetune --mode pose_local --seed 0
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from scand_hst.mt.build_windows_vit import DS, OUT_DEFAULT, UID
from scand_hst.mt.eval_frozen import OBS_F, PRED_F
from scand_hst.mt.eval_pose import build_input, joint_mask_for
from scand_hst.mt.load_model import ROOT, load
from scand_hst.mt.model_ext import forward_ext

# 3D joints with ground-truth 3D sources in the pretraining data (JTA, Human3.6M, AMASS, 3DPW); excludes eyes (32, 33: JRDB pseudo
# 3D only) and nose (37: no source dataset in paper Table 6)
JOINTS = [0, 1, 2, 3, 6, 7, 8, 13, 15, 16, 17, 20, 21, 22]
TRAIN_DIR = DS / "v1_mt_vit_train_dense"
CKPT_ROOT = ROOT / "models" / "mt_ft"
BS = {0: 128, 1: 96, 2: 64, 3: 48, 4: 40, 5: 32}
MODES = ("traj_only", "pose_local", "pose_global")


def make_model(mode, device="cuda:0", scratch=False):
    """traj_only -> ft_NBA class (trajectory tokens only); pose modes -> full class. Both initialised from the general pretrained ckpt."""
    m = load("ft_nba" if mode == "traj_only" else "pretrain", device, ckpt="pretrain")[0]
    if scratch:  # random re-initialisation of every parameterised sub-module (default torch init); no pretrained weight survives
        for mod in m.modules():
            if isinstance(mod, torch.nn.MultiheadAttention):
                mod._reset_parameters()
            elif hasattr(mod, "reset_parameters") and mod is not m:
                mod.reset_parameters()
    return m


def run_model(model, mode, xt, pm, jm):
    return model(xt, pm)[0] if mode == "traj_only" else forward_ext(model, xt, pm, jm)  # [20,B,30,2], centred frame


def load_windows(path, split=None):
    z = np.load(path)
    d = {k: z[k] for k in ("rec", "track", "target", "nb_obs", "pose_t", "pose_nb", "split")}
    d["pose_t"] = d["pose_t"].astype(np.float32); d["pose_nb"] = d["pose_nb"].astype(np.float32)
    if split is not None:
        m = d["split"] == split
        d = {k: v[m] for k, v in d.items()}
    d["k"] = (~np.isnan(d["nb_obs"][:, :, 0, 0])).sum(1)
    return d


def batch_arrays(d, ii, k, mode):
    x, origin = build_input(d["target"][ii, :OBS_F], d["nb_obs"][ii, :k], d["pose_t"][ii], d["pose_nb"][ii, :k], mode if mode != "traj_only" else "traj_only", None, uids=JOINTS)
    gt = d["target"][ii, OBS_F:] - origin[:, None]
    return x, origin, gt


def min_ade_loss(out, gt):
    pred = out[:, :, -PRED_F:].permute(1, 0, 2, 3)  # [B,K,20,2]
    dist = torch.linalg.norm(pred - gt[:, None], dim=-1)
    ade_k = dist.mean(-1)
    return ade_k.min(1).values, dist[:, :, -1].min(1).values  # per-window minADE20, minFDE20 (official: independent mins)


def evaluate(model, mode, d, jm, dev, bs_scale=1):
    model.eval()
    ade, fde = np.zeros(len(d["target"])), np.zeros(len(d["target"]))
    for k in range(6):
        idx = np.where(d["k"] == k)[0]
        for s in range(0, len(idx), BS[k] * bs_scale):
            ii = idx[s:s + BS[k] * bs_scale]
            x, _, gt = batch_arrays(d, ii, k, mode)
            with torch.no_grad():
                out = run_model(model, mode, torch.from_numpy(x).to(dev), torch.zeros(len(ii), 1 + k, device=dev), jm)
                a, f = min_ade_loss(out, torch.from_numpy(gt).to(dev))
            ade[ii], fde[ii] = a.cpu().numpy(), f.cpu().numpy()
    return ade, fde


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--train-limit", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--scratch", action="store_true", help="random init instead of final_pre_train_ckpt")
    a = ap.parse_args()
    dev = "cuda:0"
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    out = CKPT_ROOT / f"{a.mode}{'_scratch' if a.scratch else ''}_s{a.seed}{a.tag}"; out.mkdir(parents=True, exist_ok=True)
    tr = load_windows(TRAIN_DIR / "windows.npz")
    va = load_windows(OUT_DEFAULT / "windows.npz", "dev")
    if a.train_limit:
        sel = np.random.default_rng(0).choice(len(tr["target"]), a.train_limit, replace=False)
        tr = {k: v[sel] for k, v in tr.items()}
        tr["k"] = (~np.isnan(tr["nb_obs"][:, :, 0, 0])).sum(1)
    jm = joint_mask_for(a.mode if a.mode != "traj_only" else "pose_local", JOINTS) if a.mode != "traj_only" else None
    model = make_model(a.mode, dev, a.scratch)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    hist, best, rng = [], 1e9, np.random.default_rng(a.seed)
    cfg = dict(vars(a), recipe="ft_NBA: Adam 1e-4, 25 ep, lr*0.1 from epoch 20, clip 1.0, min-ADE20 loss x100, best-val ckpt", joints=JOINTS, bs=BS,
               n_train=int(len(tr["target"])), n_val=int(len(va["target"])), init="random" if a.scratch else "final_pre_train_ckpt.pth.tar")
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    ade0, fde0 = evaluate(model, a.mode, va, jm, dev)
    print(f"epoch -1 (pretrained init, no fine-tune) val minADE20 {ade0.mean():.4f} minFDE20 {fde0.mean():.4f}", flush=True)
    hist.append(dict(epoch=-1, val_minADE20=float(ade0.mean()), val_minFDE20=float(fde0.mean())))
    for ep in range(a.epochs):
        lr = a.lr * (0.1 ** (ep // (a.epochs * 4.0 / 5.0)))
        for g in opt.param_groups:
            g["lr"] = lr
        t0 = time.time(); model.train()
        batches = []
        for k in range(6):
            idx = rng.permutation(np.where(tr["k"] == k)[0])
            batches += [(k, idx[s:s + BS[k]]) for s in range(0, len(idx), BS[k])]
        rng.shuffle(batches)
        tot, n = 0.0, 0
        for k, ii in batches:
            x, _, gt = batch_arrays(tr, ii, k, a.mode)
            opt.zero_grad()
            o = run_model(model, a.mode, torch.from_numpy(x).to(dev), torch.zeros(len(ii), 1 + k, device=dev), jm)
            ade, _ = min_ade_loss(o, torch.from_numpy(gt).to(dev))
            loss = ade.mean() * 100
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss) * len(ii); n += len(ii)
        va_ade, va_fde = evaluate(model, a.mode, va, jm, dev)
        rec = dict(epoch=ep, lr=lr, train_loss=tot / n / 100, val_minADE20=float(va_ade.mean()), val_minFDE20=float(va_fde.mean()), sec=time.time() - t0)
        hist.append(rec)
        print(json.dumps(rec), flush=True)
        if rec["val_minADE20"] < best:
            best = rec["val_minADE20"]
            torch.save({"model": model.state_dict(), "epoch": ep, "val_minADE20": best, "config": cfg}, out / "best.pt")
        (out / "history.json").write_text(json.dumps(hist, indent=1))
    torch.save({"model": model.state_dict(), "epoch": a.epochs - 1, "config": cfg}, out / "last.pt")
    print("best val minADE20", best)


if __name__ == "__main__":
    main()
