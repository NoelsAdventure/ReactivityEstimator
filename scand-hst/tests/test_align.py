import numpy as np

from scand_hst.align import match_robot_rows, row_odom_indices, wrap


def _synthetic_odom(n=600, seed=0):
    rng = np.random.default_rng(seed)
    yaw = np.cumsum(rng.normal(0, 0.02, n))
    step = 0.08
    xy = np.cumsum(np.stack([np.cos(yaw), np.sin(yaw)], 1) * step, axis=0) + [100.0, -50.0]
    t = np.arange(n) * 61_000_000.0
    return np.column_stack([t, t, xy, wrap(yaw)])


def _rows(odom, start, idx):
    xy, yaw = odom[:, 2:4], odom[:, 4]
    c, s = np.cos(yaw[start]), np.sin(yaw[start])
    out = []
    for i in idx:
        dx = xy[i] - xy[start]
        out.append([c * dx[0] + s * dx[1], -s * dx[0] + c * dx[1], wrap(yaw[i] - yaw[start])])
    return np.array(out)


def test_recovers_known_offset_and_indices():
    odom = _synthetic_odom()
    idx = [200 + 4 * k + (k // 3) for k in range(20)]
    rows = _rows(odom, idx[0], idx)
    cands = match_robot_rows(rows, odom)
    assert cands[0]["start_odom_idx"] == idx[0]
    assert cands[0]["mean_resid_m"] < 1e-9
    got, err, terr = row_odom_indices(rows, odom, cands[0]["start_odom_idx"])
    assert got == idx and err < 1e-9 and terr < 1e-9


def test_wrap_keeps_angles_circular():
    assert abs(wrap(np.pi + 0.1) - (-np.pi + 0.1)) < 1e-12
    assert abs(wrap(-3 * np.pi)) - np.pi < 1e-12
