"""Pairing check for the ViTDet-H + HMR2 windows: position and pose of a window come from the SAME detection rows.

Everything is recomputed independently from the raw v2_best files (camera_people_best.parquet row `src_row` -> ox,oy,
rob_a and kp.npz kp3d[src_row]) and compared with what build_windows_vit stored.
"""
import numpy as np
import pandas as pd
import pytest

from scand_hst.mt.build_windows_vit import BEST, OUT_DEFAULT, UID, pose_odom
from scand_hst.mt.retrack_vitdet import FWD_CORR, OUT as TRK

GRID = np.arange(30) * 0.2


@pytest.fixture(scope="module")
def z():
    return np.load(OUT_DEFAULT / "windows.npz")


def _rows(rec, track):
    tr = pd.read_parquet(TRK / f"rec{rec}" / "tracks.parquet")
    return tr[tr.vtrack == track].sort_values("t_ns").drop_duplicates("t_ns").reset_index(drop=True)


def test_position_and_pose_rows_are_the_same_detection(z):
    rng = np.random.default_rng(0)
    for i in rng.choice(len(z["rec"]), 25, replace=False):
        rec, track, t0 = int(z["rec"][i]), int(z["track"][i]), z["t0_ns"][i] * 1e-9
        r = _rows(rec, track)
        raw = pd.read_parquet(BEST / f"rec{rec}" / "camera_people_best.parquet")
        kp = np.load(BEST / f"rec{rec}" / "kp.npz")["kp3d"]
        t = r.t_ns.to_numpy() * 1e-9
        tg = t0 + GRID
        sel = (t >= tg[0] - 0.5) & (t <= tg[-1] + 0.5)
        r = r[sel].reset_index(drop=True); t = t[sel]
        src = r.src_row.to_numpy()
        # (a) the stored track position is the raw HMR2 odom position of that very row + the documented forward correction
        ox, oy, a = raw.ox.to_numpy()[src], raw.oy.to_numpy()[src], raw.rob_a.to_numpy()[src]
        assert np.allclose(r.px, ox + FWD_CORR * np.cos(a), atol=1e-6) and np.allclose(r.py, oy + FWD_CORR * np.sin(a), atol=1e-6)
        assert np.allclose(raw.t_ns.to_numpy()[src], r.t_ns.to_numpy())  # same timestamp
        # (b) window target positions == linear interpolation of those rows
        exp = np.stack([np.interp(tg, t, r.px), np.interp(tg, t, r.py)], 1)
        assert np.abs(exp - z["target"][i]).max() < 1e-3
        # (c) window pose == interpolation of pose computed from kp3d[src_row] of the SAME rows (heading of that row)
        P = pose_odom(kp[src], a)  # [n,17,3]
        flat = P.reshape(len(t), -1)
        expp = np.stack([np.interp(tg[:10], t, flat[:, c]) for c in range(flat.shape[1])], 1).reshape(10, len(UID), 3)
        assert np.abs(expp - z["pose_t"][i]).max() < 1e-3
        # (d) HMR2 body height sanity: nose/neck above the pelvis and ankles below, in the odom z-up frame
        assert np.median(P[:, UID.index(13), 2]) > 0.2 and np.median(P[:, UID.index(3), 2]) < -0.4


def test_neighbour_pose_belongs_to_the_neighbour_track(z):
    rng = np.random.default_rng(1)
    idx = np.where(z["nb_track"][:, 0] >= 0)[0]
    for i in rng.choice(idx, 15, replace=False):
        rec, t0 = int(z["rec"][i]), z["t0_ns"][i] * 1e-9
        nid = int(z["nb_track"][i, 0])
        assert nid != int(z["track"][i])
        r = _rows(rec, nid)
        t = r.t_ns.to_numpy() * 1e-9
        tg = t0 + GRID[:10]
        assert t.min() <= tg[0] + 1e-6 and t.max() >= tg[-1] - 1e-6
        exp = np.stack([np.interp(tg, t, r.px), np.interp(tg, t, r.py)], 1)
        assert np.abs(exp - z["nb_obs"][i, 0]).max() < 1e-3
        raw_kp = np.load(BEST / f"rec{rec}" / "kp.npz")["kp3d"][r.src_row.to_numpy()]
        P = pose_odom(raw_kp, r.rob_a.to_numpy()).reshape(len(t), -1)
        expp = np.stack([np.interp(tg, t, P[:, c]) for c in range(P.shape[1])], 1).reshape(10, len(UID), 3)
        assert np.abs(expp - z["pose_nb"][i, 0]).max() < 1e-3
