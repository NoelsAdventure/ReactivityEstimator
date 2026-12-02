import numpy as np

from scand_hst import match_core as mc


def _fake(monkeypatch, tracks):
    t = np.arange(0, 6e9, 1e8).astype(np.int64)
    monkeypatch.setattr(mc, "pose_at", lambda rec, tq: (np.zeros_like(np.asarray(tq, float)),) * 3)
    monkeypatch.setattr(mc, "tracks", lambda rec, kind: {k: (t, v(t / 1e9)) for k, v in tracks.items()})
    return t


def test_score_picks_nearest_track_and_reports_margin(monkeypatch):
    tracks = {1: lambda s: np.c_[2 + 0 * s, s], 2: lambda s: np.c_[2 + 0 * s, s + 2.0], 3: lambda s: np.c_[8 + 0 * s, s]}
    t = _fake(monkeypatch, tracks)
    tq = t[10:30:2]
    pq = np.c_[np.full(len(tq), 2.2), tq / 1e9 + 0.1]
    sc = mc.score(0, "camera", tq, pq)
    assert sc.track.iloc[0] == 1 and mc.margin(sc) > 1.0


def test_score_needs_coverage(monkeypatch):
    t = _fake(monkeypatch, {1: lambda s: np.c_[s * 0, s]})
    sc = mc.score(0, "camera", np.array([t[0] - int(5e9)] * 6, np.int64), np.zeros((6, 2)))
    assert len(sc) == 0


def test_assign_is_one_to_one():
    import pandas as pd

    a = pd.DataFrame({"track": [5, 6], "median_d": [0.5, 0.6]})
    b = pd.DataFrame({"track": [5, 6], "median_d": [0.4, 2.5]})
    out = mc.assign({"a": a, "b": b})
    assert out["a"] == 6 and out["b"] == 5 or out["a"] == 5 and out["b"] == 6
    assert out["a"] != out["b"]
