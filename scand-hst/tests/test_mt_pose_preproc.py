"""Independent verification of the pose input path against the OFFICIAL code (not against our own forward).

A. build_input (our adapter) == official `batch_process_coords_eval` applied to the raw (un-centred) 30-frame joints
   tensor, for the local and global pose conventions, with real windows (target + neighbours, real HMR2 pose).
B. forward_ext with a deterministic joint mask == the official forward run with applymask=True whose randomness is pinned
   (torch.rand / torch.randperm patched) so the official code drops exactly the same joints. Covers the full set, the 17
   available joints, pelvis only, and a random subset, with non-zero pose input.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from scand_hst.mt.build_windows_vit import OUT_DEFAULT, UID
from scand_hst.mt.eval_pose import build_input, joint_mask_for
from scand_hst.mt.load_model import REPO, load
from scand_hst.mt.model_ext import J_UNI, TOK, forward_ext

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU")


def _official_dataset_module():
    spec = importlib.util.spec_from_file_location("mt_official_dataset", REPO / "ft_NBA" / "dataset.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def wins():
    z = np.load(OUT_DEFAULT / "windows.npz")
    k = (~np.isnan(z["nb_obs"][:, :, 0, 0])).sum(1)
    ii = np.where(k == 3)[0][:6]
    return {a: z[a][ii] for a in ("target", "nb_obs", "pose_t", "pose_nb")}


@pytest.mark.parametrize("mode", ["pose_local", "pose_global"])
def test_adapter_equals_official_batch_process_coords_eval(wins, mode):
    ds = _official_dataset_module()
    B, k = len(wins["target"]), 3
    N = 1 + k
    rng = np.random.default_rng(0)
    # raw, UN-centred joints tensor [B, N, 30, 81, 4] as the official dataset cache would hold it
    joints = np.zeros((B, N, 30, TOK, 4), np.float32)
    pos = np.concatenate([wins["target"][:, None, :10], wins["nb_obs"][:, :k]], 1)             # [B,N,10,2]
    pose = np.concatenate([wins["pose_t"][:, None], wins["pose_nb"][:, :k]], 1)                # [B,N,10,17,3] local offsets
    fut = rng.normal(size=(B, N, 20, 2), scale=5.0).astype(np.float32)                         # arbitrary future (must not matter)
    joints[:, :, :10, 0, :2] = pos
    joints[:, :, 10:, 0, :2] = fut
    for q, u in enumerate(UID):
        v = pose[:, :, :, q].copy()
        if mode == "pose_global":
            v[..., :2] += pos
        joints[:, :, :10, 3 + u, :3] = v
        joints[:, :, 10:, 3 + u, :3] = rng.normal(size=(B, N, 20, 3)).astype(np.float32)       # arbitrary future pose
    cfg = {"TRAIN": {"input_track_size": 10, "output_track_size": 20}}
    in_j, _, _, _, _, last_ego = ds.batch_process_coords_eval(torch.from_numpy(joints.copy()), torch.zeros(B, N, 30, TOK), torch.zeros(B, N), cfg)
    mine, origin = build_input(wins["target"][:, :10], wins["nb_obs"][:, :k], wins["pose_t"], wins["pose_nb"][:, :k], mode, None)
    assert np.allclose(in_j.numpy(), mine, atol=1e-5)
    assert np.allclose(last_ego.numpy(), origin, atol=1e-5)
    # explicit statement of the convention: every pose joint token is p_t - p_{t_last} (own last observed value)
    n, q, u = 1, 4, UID[4]
    own = joints[:, n, :10, 3 + u, :3]
    assert np.allclose(mine[:, :, n * TOK + 3 + u, :3], own - own[:, 9:10], atol=1e-5)


def _pinned_official(model, x, pm, dropped):
    """Official forward(applymask=True) with torch.rand/randperm pinned so exactly `dropped` joints are removed and no other masking occurs."""
    n_false = len(dropped)
    r = (n_false + 0.5) / J_UNI
    real_rand, real_perm = torch.rand, torch.randperm
    kept = [j for j in range(J_UNI) if j not in set(dropped)]

    def fake_rand(*size, **kw):
        s = size[0] if size and isinstance(size[0], (tuple, list)) else size
        return torch.tensor([r]) if tuple(s) == (1,) else torch.ones(tuple(s))

    torch.rand = fake_rand
    torch.randperm = lambda n, **kw: torch.tensor(list(dropped) + kept)
    try:
        with torch.no_grad():
            return model(x, pm, applymask=True)[0]
    finally:
        torch.rand, torch.randperm = real_rand, real_perm


@pytest.mark.parametrize("name", ["all39", "available17", "pelvis_only", "random9"])
def test_forward_ext_equals_official_with_pinned_joint_drop(wins, name):
    model = load("pretrain", "cuda:0")[0]
    mask = {"all39": torch.ones(J_UNI, dtype=torch.bool), "available17": joint_mask_for("pose_local"), "pelvis_only": joint_mask_for("pelvis_local")}.get(name)
    if mask is None:
        mask = torch.zeros(J_UNI, dtype=torch.bool); mask[torch.tensor([0, 3, 9, 13, 17, 22, 28, 33, 37])] = True
    if name == "all39":  # official applymask=True can never drop zero joints (int(39*r) with r<1 is fine for 0 only when r<1/39)
        pytest.skip("covered by test_forward_ext_matches_official_forward_when_all_joints_kept")
    B, k = len(wins["target"]), 3
    x, _ = build_input(wins["target"][:, :10], wins["nb_obs"][:, :k], wins["pose_t"], wins["pose_nb"][:, :k], "pose_global", None)
    xt = torch.from_numpy(x); pm = torch.zeros(B, 1 + k, device="cuda:0")  # official eval moves the mask to the device itself
    dropped = [j for j in range(J_UNI) if not bool(mask[j])]
    ref = _pinned_official(model, xt, pm, dropped)
    got = forward_ext(model, xt, pm, mask)
    assert torch.allclose(ref, got, atol=1e-4), float((ref - got).abs().max())
    # sanity: the pose content must matter in this configuration (otherwise the equality would be vacuous)
    kept_nonpelvis = [u for u in UID if u != 0 and bool(mask[u])]
    if kept_nonpelvis:
        x2 = x.copy(); x2[:, :, 3 + kept_nonpelvis[0]::TOK, :3] += 1.0  # perturb a KEPT joint for every person
        assert not torch.allclose(got, forward_ext(model, torch.from_numpy(x2), pm, mask), atol=1e-3)
    dropped_in_uid = [u for u in UID if not bool(mask[u])]
    if dropped_in_uid:  # perturbing a DROPPED joint must change nothing
        x3 = x.copy(); x3[:, :, 3 + dropped_in_uid[0]::TOK, :3] += 1.0
        assert torch.allclose(got, forward_ext(model, torch.from_numpy(x3), pm, mask), atol=1e-5)
