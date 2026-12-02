"""Save the frozen (zero-shot) Multi-Transmotion per-head predictions on the test windows (traj_only input, as in eval_pose).
Output: <dir>/zero_shot_heads_traj_only.npz  pred [N_test,20 heads,20 steps,2] target-centred, idx (window ids).
Run: CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python -m scand_hst.mt.save_zero_shot_heads"""
import numpy as np, torch
from pathlib import Path
from scand_hst.mt.build_windows_vit import OUT_DEFAULT
from scand_hst.mt.eval_frozen import OBS_F, PRED_F
from scand_hst.mt.eval_pose import build_input, joint_mask_for
from scand_hst.mt.load_model import load
from scand_hst.mt.model_ext import forward_ext

d = Path(OUT_DEFAULT); dev = "cuda:0"
model, _, _ = load("pretrain", dev)
z = np.load(d / "windows.npz")
tgt, nb, pt, pnb, split = z["target"], z["nb_obs"], z["pose_t"], z["pose_nb"], z["split"]
te = np.where(split == "test")[0]
k_of = (~np.isnan(nb[:, :, 0, 0])).sum(1)
pred = np.zeros((len(te), 20, PRED_F, 2), np.float32)
pos = {w: i for i, w in enumerate(te)}
jm = joint_mask_for("traj_only")
for k in range(nb.shape[1] + 1):
    idx = te[k_of[te] == k]
    bs = {0: 256, 1: 128, 2: 64, 3: 48, 4: 32, 5: 24}[k]
    for s in range(0, len(idx), bs):
        ii = idx[s:s + bs]
        x, origin = build_input(tgt[ii, :OBS_F], nb[ii, :k], pt[ii], pnb[ii, :k], "traj_only", np.arange(len(ii)))
        with torch.no_grad():
            out = forward_ext(model, torch.from_numpy(x).to(dev), torch.zeros(len(ii), 1 + k, device=dev), jm)
        out = out[0] if isinstance(out, tuple) else out
        ph = out[:, :, -PRED_F:].permute(1, 0, 2, 3).float().cpu().numpy()
        for a, w in enumerate(ii):
            pred[pos[w]] = ph[a]
np.savez_compressed(d / "zero_shot_heads_traj_only.npz", pred=pred, idx=te)
gt = tgt[te, OBS_F:] - tgt[te, OBS_F - 1][:, None]
e = np.linalg.norm(pred - gt[:, None], axis=-1)
print("minADE", e.mean(-1).min(1).mean(), "meanADE-of-heads", e.mean(-1).mean(), "mean-of-20 ADE", np.linalg.norm(pred.mean(1) - gt, axis=-1).mean())
