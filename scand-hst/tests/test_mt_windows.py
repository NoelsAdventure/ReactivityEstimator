import numpy as np
import pandas as pd
import pytest

from scand_hst.mt import build_windows as bw
from scand_hst.mt.eval_frozen import OBS_F, PRED_F, DT, cv_pred, errors, make_input

REC = 100


@pytest.fixture(scope="module")
def rec_windows():
    return bw.build_rec(REC)[0]


def test_windows_inside_continuous_observed_segments(rec_windows):
    d = pd.read_parquet(bw.UNI / f"rec{REC}" / "lidar_kf_states.parquet")
    d = d[d.source == "observed"]
    rng = np.random.default_rng(0)
    for i in rng.choice(len(rec_windows), 40, replace=False):
        _, tr, t0_ns, tgt, nb, nid = rec_windows[i]
        t = np.sort(d[d.kf_track == tr].t_ns.to_numpy()) * 1e-9
        t0 = t0_ns * 1e-9
        inside = t[(t >= t0 - 1e-6) & (t <= t0 + bw.GRID[-1] + 1e-6)]
        assert len(inside) >= 2
        assert np.diff(inside).max() <= bw.MAX_GAP_S + 1e-6  # no interpolation across a gap
        assert t[0] <= t0 + 1e-6 and t[-1] >= t0 + bw.GRID[-1] - 1e-6  # no extrapolation
        assert np.isfinite(tgt).all()


def test_neighbours_observation_only_and_not_target(rec_windows):
    for _, tr, _, tgt, nb, nid in rec_windows[::50]:
        assert nb.shape[1] == OBS_F  # neighbours carry no future frames
        assert tr not in nid[nid >= 0]
        valid = nid >= 0
        assert np.isfinite(nb[valid]).all() and np.isnan(nb[~valid]).all()


def test_model_input_uses_obs_only_and_centres_on_target_last_obs():
    rng = np.random.default_rng(0)
    tgt = rng.normal(size=(3, 30, 2)).astype(np.float32)
    nb = rng.normal(size=(3, 2, 10, 2)).astype(np.float32)
    x1, o1 = make_input(tgt[:, :OBS_F], nb)
    tgt2 = tgt.copy(); tgt2[:, OBS_F:] += 100.0  # change the FUTURE only
    x2, o2 = make_input(tgt2[:, :OBS_F], nb)
    assert np.array_equal(x1, x2) and np.array_equal(o1, o2)
    assert np.allclose(x1[:, OBS_F - 1, 0, :2], 0)  # target at origin on its last observed frame
    assert np.allclose(o1, tgt[:, OBS_F - 1])  # round trip: centred + origin = odom
    assert (x1[:, :, 1:81] == 0).all()  # pose/box tokens untouched (missing modality)


def test_cv_baseline_exact_on_straight_track():
    v = np.array([1.2, -0.5])
    t = (np.arange(30) - (OBS_F - 1)) * DT
    tgt = (t[:, None] * v[None])[None].astype(np.float64)
    p = cv_pred(tgt[:, :OBS_F])
    assert np.abs(p - tgt[:, OBS_F:]).max() < 1e-9
    # errors(): perfect hypothesis -> zero oracle error
    o = tgt[:, OBS_F - 1]
    ph = (tgt[:, OBS_F:] - o[:, None])[:, None].repeat(20, 1)
    e = errors(ph, tgt[:, OBS_F:], o)
    assert e["oracle_ade"][0] < 1e-9 and e["oracle_fde"][0] < 1e-9


def test_split_disjoint_by_recording():
    z = np.load(bw.OUT_DEFAULT / "windows.npz")
    rec, sp = z["rec"], z["split"]
    sets = {s: set(rec[sp == s].tolist()) for s in ("train", "dev", "test")}
    assert not (sets["train"] & sets["dev"]) and not (sets["train"] & sets["test"]) and not (sets["dev"] & sets["test"])
