import numpy as np
import pytest
import torch

from scand_hst.mt.load_model import load
from scand_hst.mt.model_ext import J_UNI, TOK, forward_ext

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU")


@pytest.fixture(scope="module")
def model():
    return load("pretrain", "cuda:0")[0]


def _x(B=3, N=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.zeros(B, 10, N * TOK, 4)
    for n in range(N):
        x[:, :, n * TOK, :2] = torch.randn(B, 10, 2, generator=g).cumsum(1) * 0.2
    return x


def test_forward_ext_matches_official_forward_when_all_joints_kept(model):
    x = _x(); pm = torch.zeros(3, 2, device="cuda:0")
    with torch.no_grad():
        ref = model(x, pm, applymask=False)[0]
        got = forward_ext(model, x, pm, joint_mask=torch.ones(J_UNI, dtype=torch.bool))
    assert torch.allclose(ref, got, atol=1e-4)


def test_pose_values_change_output_only_through_kept_tokens(model):
    x = _x(); pm = torch.zeros(3, 2, device="cuda:0")
    mask = torch.zeros(J_UNI, dtype=torch.bool); mask[[0, 15, 20]] = True
    x2 = x.clone(); x2[:, :, 3 + 5, :3] = 5.0  # a DROPPED joint (id 5): must not matter
    x3 = x.clone(); x3[:, :, 3 + 15, :3] = torch.randn(3, 10, 3)  # a KEPT joint (id 15): must matter
    with torch.no_grad():
        a = forward_ext(model, x, pm, mask); b = forward_ext(model, x2, pm, mask); c = forward_ext(model, x3, pm, mask)
    assert torch.allclose(a, b, atol=1e-5) and not torch.allclose(a, c, atol=1e-3)


def test_pose_odom_axes_and_heading_rotation():
    from scand_hst.mt.build_windows_vit import UID, pose_odom
    k = np.zeros((1, 17, 3), np.float32)
    k[0, 11] = [-0.1, 0.0, 0.0]; k[0, 12] = [0.1, 0.0, 0.0]       # hips (model frame: x right, y down, z forward)
    k[0, 0] = [0.0, -0.65, 0.2]                                    # nose: above the hips (y negative) and 0.2 m forward
    p0 = pose_odom(k, np.array([0.0]))[0]
    nose = p0[UID.index(37)]
    assert abs(nose[2] - 0.65) < 1e-6 and abs(nose[0] - 0.2) < 1e-6   # z up, forward = +x at heading 0
    p90 = pose_odom(k, np.array([np.pi / 2]))[0][UID.index(37)]
    assert abs(p90[1] - 0.2) < 1e-6 and abs(p90[0]) < 1e-6            # heading +90 deg: forward = +y
    assert np.allclose(p0[UID.index(0)], 0)                            # pelvis = mid-hip = origin
