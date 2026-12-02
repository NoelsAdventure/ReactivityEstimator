"""TF batch builder for Stage 2A (released motion only): numpy store -> dict for HybridVAE. Positions are divided by one train-only scalar."""
import json

import numpy as np

from common import OUT, STORE, T, WS, edge_targets, load_store, split_indices  # noqa: F401

NORM = STORE.parent / "norm_controlled.json"


def scale():
    return float(np.mean(json.loads(NORM.read_text())["pos_xy_std"]))


def standardise_skel(raw):
    nm = json.loads((WS / "datasets/scand_stars_aligned/v1_stage2/norm_controlled.json").read_text()); mu, sd = np.array(nm["skel_mean"], np.float32), np.maximum(np.array(nm["skel_std"], np.float32), 1e-3)
    return ((raw - mu) / sd).astype(np.float32)


def _cues_file():
    """2B lidar store: cues_lidar.npz; 2A released store: cues_released.npz (cue_features.py, CUE_DIR=v1_stage2)."""
    p = STORE.parent / "cues_lidar.npz"; return p if p.exists() else STORE.parent / "cues_released.npz"


def cue_feats10(head, body, hok, bok, pos, rob):
    """The 10 derived cue features (same as cue_arch_all399.py): mean cos/sin over observed steps of body and head yaw relative to the walking heading, head-body, head and body relative to the bearing to the robot; 0 where missing."""
    wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
    hd = pos[..., 2]; xy = pos[..., :2]; bearing = np.arctan2((rob[..., :2] - xy)[..., 1], (rob[..., :2] - xy)[..., 0]); F = np.zeros(head.shape[:2] + (10,), np.float32)
    def circ(delta, ok, k):
        n = ok.sum(-1); F[..., k] = np.where(ok, np.cos(delta), 0).sum(-1) / np.maximum(n, 1); F[..., k + 1] = np.where(ok, np.sin(delta), 0).sum(-1) / np.maximum(n, 1)
    circ(wrap(body - hd), bok, 0); circ(wrap(head - hd), hok, 2); circ(wrap(head - body), hok & bok, 4); circ(wrap(head - bearing), hok, 6); circ(wrap(body - bearing), bok, 8); return F


def cuevec_stats(store):
    """Mean and std of the 10 features over the TRAINING people of the store (the standardisation of the encoder input)."""
    from common import target_nodes
    c = np.load(_cues_file()); F = cue_feats10(c["head"], c["body"], c["head_ok"], c["body_ok"], store["pos"], store["robot"][:, None]); r_, p_, _ = target_nodes(store, split_indices(store)["train"]); x = F[r_, p_]; return x.mean(0), x.std(0) + 1e-6


def cuevec_array(F, mu, sd, has_any, T_=20):
    """[N,P,10] features -> [N,P,T,10] encoder input: standardised, repeated over the steps, NaN (masked) for people with no head or body cue at all."""
    v = ((F - mu) / sd).astype(np.float32)[:, :, None, :].repeat(T_, 2); v[~has_any] = np.nan; return v


def add_cuevec(store):
    """store["cue_vec"] [N,P,T,10]: the 10 derived cue features of each person as a per-step encoder input (masked where the person has no cue)."""
    c = np.load(_cues_file()); F = cue_feats10(c["head"], c["body"], c["head_ok"], c["body_ok"], store["pos"], store["robot"][:, None]); mu, sd = cuevec_stats(store)
    store["cue_vec"] = cuevec_array(F, mu, sd, c["head_ok"].any(-1) | c["body_ok"].any(-1)); return store


def add_skeleton(store):
    """Attach store["skel_x"] [N,P,T,99]: standardised BlazePose world landmarks, NaN where missing / link tier < 3 (train-only mean/std of the released store)."""
    if "skel" in store: raw = np.where((store["skel_tier"] >= 3)[..., None, None] & store["skel_obs"][..., None], store["skel"], np.nan)
    else: raw = np.load(STORE.parent / "skel_aligned.npz")["skel"]
    store["skel_x"] = standardise_skel(raw); return store


def head_input(head, ok):
    """HST head-orientation input: [cos, sin] of the head yaw in the window frame, NaN where the head cue is missing (masked by PreprocessLayer)."""
    x = np.stack([np.cos(head), np.sin(head)], -1).astype(np.float32); return np.where(ok[..., None], x, np.nan)


def prefix_aug(store, idx, rng, p):
    """Training-time online augmentation: with probability p an episode only exposes its first k rows (k uniform in 1..T) to the ENCODER, for the people and the robot; the loss still reconstructs the full window, so the model learns to
    predict from short histories. Returns a store copy with in_valid [N,P,T] and robot_valid [N,T]."""
    N, P = store["person_valid"].shape; iv = np.ones((N, P, T), bool); rv = np.ones((N, T), bool)
    for e in idx[rng.random(len(idx)) < p]:
        k = int(rng.integers(1, T + 1)); iv[e, :, k:] = False; rv[e, k:] = False
    return dict(store, in_valid=iv, robot_valid=rv)


def add_head(store):
    """store["head_x"] [N,P,T,2] for the 2B lidar store from v1_stage2b/cues_lidar.npz (cue_features.py)."""
    c = np.load(_cues_file()); store["head_x"] = head_input(c["head"], c["head_ok"]); return store


def add_cue_targets(store):
    """Auxiliary pretraining target (lidar store only): head and body yaw relative to the person's walking heading, as cos/sin, masked where the cue is missing.
    cue_t [N,P,T,4] = [cos, sin of body-heading, cos, sin of head-heading]; cue_m [N,P,T,2] = [body_ok, head_ok]. Source: v1_stage2b/cues_lidar.npz (cue_features.py)."""
    c = np.load(_cues_file()); hd = store["pos"][..., 2]; wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
    db, dh = wrap(c["body"] - hd), wrap(c["head"] - hd); ok = np.stack([c["body_ok"], c["head_ok"]], -1) & store["person_valid"][..., None, None] & np.isfinite(hd)[..., None]   # no target where the person's own heading is missing (masked fused windows)
    t = np.stack([np.cos(db), np.sin(db), np.cos(dh), np.sin(dh)], -1); store["cue_t"] = np.where(np.repeat(ok, 2, -1), t, 0).astype(np.float32); store["cue_m"] = ok; return store


def make_batch(store, idx, s, order=None):
    idx = np.asarray(idx)
    pv = store["person_valid"][idx]
    need = max(1, int(pv.sum(1).max()))
    A = next(b for b in (4, 8, 12, 16, 21) if b >= need)  # fixed agent buckets: static shapes, a handful of traces
    pv = pv[:, :A]
    pos = store["pos"][idx][:, :A]
    robot = store["robot"][idx]
    iv = store["in_valid"][idx][:, :A] if "in_valid" in store else None  # input-only mask (prefix training): the reconstruction target below still uses the full window
    xy = np.where(pv[:, :, None, None], pos[..., :2] / s, np.nan)
    if iv is not None: xy = np.where(iv[..., None], xy, np.nan)
    position = np.concatenate([xy, np.where(np.isnan(xy[..., :1]), np.nan, 0.0)], -1).astype(np.float32)
    orient = np.where(pv[:, :, None, None], pos[..., 2:3], np.nan).astype(np.float32)
    if iv is not None: orient = np.where(iv[..., None], orient, np.nan).astype(np.float32)
    t = np.repeat(store["t_s"][idx][:, None], A, 1).astype(np.float32)
    e, _, _ = edge_targets(robot, pos, pv)
    tm = pv[:, :, None] & store["pos_valid"][idx][:, :A]  # rows with a real observation (the target of the reconstruction loss exists only there); prefix training keeps using the full window
    nt = np.concatenate([np.ones((len(idx), 1, T), bool), tm], 1); pm = nt[:, :, None, :] & nt[:, None, :, :]   # [B,N,N,T] both endpoints observed at row t
    pd_ = pm.copy(); pd_[..., 1:] = pm[..., 1:] & pm[..., :-1]   # step-difference channels (4 to 7) also need row t-1
    edge_tmask = np.stack([pm] * 4 + [pd_] * 4, -1)
    rv = store["robot_valid"][idx] if "robot_valid" in store else np.ones((len(idx), T), bool)  # causal evaluation hides the robot's future rows too
    rpos = np.where(rv[..., None], np.concatenate([robot[..., :2] / s, np.zeros_like(robot[..., :1])], -1), np.nan).astype(np.float32)
    kp = {"agents/keypoints": np.where(pv[:, :, None, None], store["skel_x"][idx][:, :A], np.nan).astype(np.float32)} if "skel_x" in store else {}
    if "cue_vec" in store: kp = kp | {"agents/cuevec": np.where(pv[:, :, None, None], store["cue_vec"][idx][:, :A], np.nan).astype(np.float32)}
    if "head_x" in store: kp = kp | {"agents/gaze": np.where(pv[:, :, None, None], store["head_x"][idx][:, :A], np.nan).astype(np.float32)}
    if "cue_t" in store: kp = kp | {"cue_target": store["cue_t"][idx][:, :A], "cue_mask": store["cue_m"][idx][:, :A]}
    return kp | {"agents/position": position, "agents/orientation": orient, "time_s": t,
            "robot/position": rpos, "robot/orientation": np.where(rv[..., None], robot[..., 2:3], np.nan).astype(np.float32), "robot/time_s": store["t_s"][idx].astype(np.float32),
            "step_valid": np.repeat(pv[:, :, None], T, 2) & store["pos_valid"][idx][:, :A] & (iv if iv is not None else True), "person_valid": pv,
            "robot_valid": rv, "edge_target": e, "edge_tmask": edge_tmask}
