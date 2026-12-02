"""Shared Stage 2A pieces: store loading, STARS-format edge targets, saved probe subsets, the frozen-latent probe and metrics.

2A = released STARS motion only (stars_release_m / hybrid_release_m). Nothing here reads skeletons, links, images or lidar.
Edge targets follow stars/src/dataloaders/socialnav_to_hdf5_v3.py exactly: for every ordered pair (i, j) of nodes (node 0 = robot, then
people in released order) and every step t, [rel_x, rel_y, cos_rel, sin_rel] of j in i's frame, then the first difference of those four
over t (zeros at t=0). Released people have all 20 steps, so there is no missing-step masking in 2A; only padded people are masked.
"""

import json
import os
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
STORE = Path(os.environ.get("S2_STORE", WS / "datasets/scand_stars_aligned/v1_stage2/stage2_v1.npz"))  # S2_STORE / S2_OUT select the 2B (lidar) store
OUT = Path(os.environ.get("S2_OUT", WS / "datasets/scand_stars_aligned/v1_stage2/stage2a"))
CLASSES = ["avoid", "follow", "overtake", "yield", "not_consider"]
T = int(os.environ.get("S2_T", 20))


def load_store():
    z = np.load(STORE, allow_pickle=False)
    return {k: z[k] for k in z.files}


def split_indices(store, protocol="controlled"):
    import pandas as pd
    ep = pd.read_parquet(STORE.parent / "episodes.parquet")
    col = "controlled_split" if protocol == "controlled" else "release_split"
    assert (ep.episode.values == store["episode"]).all()
    return {s: np.where(ep[col].values == s)[0] for s in ep[col].unique()}


def edge_targets(robot, people, person_valid):
    """robot [B,T,3], people [B,P,T,3] (x,y,theta), person_valid [B,P] -> edges [B,N,N,T,8] with N=1+P, and node_valid [B,N].

    Diagonal and padded-node entries are zero; the caller masks with node_valid (pair valid = both endpoints valid, i != j).
    """
    B, P = person_valid.shape
    node = np.concatenate([robot[:, None], np.nan_to_num(people)], 1).astype(np.float64)  # [B,N,T,3]
    valid = np.concatenate([np.ones((B, 1), bool), person_valid], 1)
    pos, th = node[..., :2], node[..., 2]
    ci, si = np.cos(th), np.sin(th)
    d = pos[:, None, :, :, :] - pos[:, :, None, :, :]  # [B,i,j,T,2] = pos_j - pos_i
    ci_, si_ = ci[:, :, None], si[:, :, None]
    rx = ci_ * d[..., 0] + si_ * d[..., 1]
    ry = -si_ * d[..., 0] + ci_ * d[..., 1]
    cj, sj = ci[:, None, :], si[:, None, :]
    cr = cj * ci_ + sj * si_
    sr = sj * ci_ - cj * si_
    rel = np.stack([rx, ry, cr, sr], -1)  # [B,N,N,T,4]
    dl = np.zeros_like(rel)
    dl[..., 1:, :] = rel[..., 1:, :] - rel[..., :-1, :]
    e = np.concatenate([rel, dl], -1).astype(np.float32)
    pair = valid[:, :, None] & valid[:, None, :] & ~np.eye(1 + P, dtype=bool)[None]
    e = e * pair[..., None, None]
    return e, valid, pair


def target_nodes(store, idx):
    """For every real person in the episodes `idx`: (episode row, person slot, label)."""
    pe, lab = store["person_valid"][idx], store["label"][idx]
    r, p = np.where(pe)
    return idx[r], p, lab[r, p].astype(int)


def label_subsets(n, fractions=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0), seeds=(0, 1, 2)):
    """Uniform label-independent subsets of the train people; nested within a seed. Indices into the train-people list."""
    out = {}
    for s in seeds:
        perm = np.random.default_rng(1000 + s).permutation(n)
        for f in fractions:
            out[f"{f}_{s}"] = np.sort(perm[: max(1, int(round(f * n)))]).tolist()
    return out


def metrics(y, pred):
    """accuracy, per-class P/R/F1 with explicit zero support, macro_F1_3 (avoid, follow, not_consider), macro_F1_5_fixed, confusion."""
    y, pred = np.asarray(y), np.asarray(pred)
    cm = np.zeros((5, 5), int)
    np.add.at(cm, (y, pred), 1)
    res = {"n": int(len(y)), "accuracy": float((y == pred).mean()), "support": cm.sum(1).tolist(), "confusion": cm.tolist(), "per_class": {}}
    f1 = {}
    for c, name in enumerate(CLASSES):
        tp, fp, fn = cm[c, c], cm[:, c].sum() - cm[c, c], cm[c].sum() - cm[c, c]
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        f1[name] = f
        res["per_class"][name] = {"precision": float(pr), "recall": float(rc), "f1": float(f), "support": int(cm[c].sum()), "predicted": int(cm[:, c].sum())}
    res["macro_F1_3"] = float(np.mean([f1["avoid"], f1["follow"], f1["not_consider"]]))
    res["macro_F1_5_fixed"] = float(np.mean(list(f1.values())))
    return res


def fit_probe(x_tr, y_tr, x_dev, y_dev, epochs=400, lr=1e-2, wd=0.0, seed=0, device="cuda"):
    """Linear(256,5) on frozen latents, full-batch Adam, cross-entropy, unweighted. The dev split picks the epoch (macro_F1_5_fixed)."""
    import torch
    g = torch.Generator().manual_seed(seed)
    lin = torch.nn.Linear(x_tr.shape[1], 5)
    with torch.no_grad():
        lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) * 0.01)
        lin.bias.zero_()
    lin = lin.to(device)
    xt, yt = torch.tensor(x_tr, dtype=torch.float32, device=device), torch.tensor(y_tr, device=device)
    xd = torch.tensor(x_dev, dtype=torch.float32, device=device)
    opt = torch.optim.Adam(lin.parameters(), lr=lr, weight_decay=wd)
    best, best_state = -1, None
    for ep in range(epochs):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(lin(xt), yt).backward()
        opt.step()
        if ep % 10 == 9 or ep == epochs - 1:
            with torch.no_grad():
                m = metrics(y_dev, lin(xd).argmax(1).cpu().numpy())["macro_F1_5_fixed"]
            if m > best:
                best, best_state = m, {k: v.clone() for k, v in lin.state_dict().items()}
    lin.load_state_dict(best_state)
    return lin, best


def probe_predict(lin, x, device="cuda"):
    import torch
    with torch.no_grad():
        return lin(torch.tensor(x, dtype=torch.float32, device=device)).argmax(1).cpu().numpy()


def short_store(store, idx, rng, p, raw_dt=0.2569):
    """Training-time augmentation (arm B1): a copy of `store` where each episode in `idx` is, with probability p, replaced by an SNS-style short window: 10 consecutive rows starting at a random row
    s in [0, 10], re-expressed in the robot frame at row s, linearly interpolated to 20 rows (heading by cos/sin), physical time linspace(0, 9*raw_dt, 20) -- the convention of
    p2r_lidar_test_build.py. A row is valid only if both interpolation neighbours are valid. Only robot, pos, pos_valid and t_s change."""
    out = dict(store); robot, pos, pv, ts = store["robot"].copy(), store["pos"].copy(), store["pos_valid"].copy(), store["t_s"].copy()
    x = np.linspace(0, 9, T); i0 = np.floor(x).astype(int); i1 = np.minimum(i0 + 1, 9); w = (x - i0).astype(np.float32)
    def interp(a, k):  # a [...,10,k]
        return a[..., i0, :] * (1 - w[:, None]) + a[..., i1, :] * w[:, None]
    wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
    for e in idx[rng.random(len(idx)) < p]:
        s = int(rng.integers(0, 11)); R = slice(s, s + 10); x0, y0, th0 = store["robot"][e, s]; c, sn = np.cos(th0), np.sin(th0)
        def reframe(a):  # a [...,10,3] (x,y,theta) -> frame at row s
            xy = np.nan_to_num(a[..., :2]) - np.array([x0, y0]); xr = np.stack([c * xy[..., 0] + sn * xy[..., 1], -sn * xy[..., 0] + c * xy[..., 1]], -1)
            return np.concatenate([xr, wrap(np.nan_to_num(a[..., 2:3]) - th0)], -1)
        def resample(a):  # a [...,10,3]
            xy = interp(a[..., :2], 2); cs = interp(np.cos(a[..., 2:3]), 1); sn_ = interp(np.sin(a[..., 2:3]), 1)
            return np.concatenate([xy, np.arctan2(sn_, cs)], -1).astype(np.float32)
        robot[e] = resample(reframe(store["robot"][e, R])); pos[e] = resample(reframe(store["pos"][e][:, R]))
        v = store["pos_valid"][e][:, R]; pv[e] = v[:, i0] & v[:, i1]; ts[e] = np.linspace(0, 9 * raw_dt, T, dtype=np.float32)
        pos[e] = np.where(pv[e][..., None], pos[e], np.nan)
    out.update(robot=robot, pos=pos, pos_valid=pv, t_s=ts); return out
