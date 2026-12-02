"""Old LiDAR tracks re-expressed with Kalman-smoothed positions. For each detection of an old nearest-neighbour track (v1_bulk/rec<N>/lidar_tracks.parquet) the SAME detection is found in the Kalman run
(v1_unified/rec<N>/lidar_kf_obs.parquet, joined on scan and detection centre) and the Kalman posterior position of its (confirmed) Kalman track at that scan is used instead of the raw centre. Detections that are not in a
confirmed Kalman track are dropped (they become gaps). Output has the same shape as match_core.tracks(rec, "lidar"): {old track id: (t_ns int64 array, xy [n,2] odom frame)}, so every downstream builder works unchanged."""
from functools import lru_cache
import numpy as np, pandas as pd
from . import match_core as mc
from .unify_lidar import UNI


@lru_cache(maxsize=8)
def kf_tracks(rec):
    old = pd.read_parquet(mc.BULK / f"rec{rec}/lidar_tracks.parquet"); ob = pd.read_parquet(UNI / f"rec{rec}/lidar_kf_obs.parquet"); st = pd.read_parquet(UNI / f"rec{rec}/lidar_kf_states.parquet")
    key = lambda d: d.scan.astype(str) + "_" + d.ox.round(4).astype(str) + "_" + d.oy.round(4).astype(str)
    ob = ob[ob.confirmed_final == True].assign(k=key(ob[ob.confirmed_final == True])); old = old.assign(k=key(old))
    j = old.merge(ob[["k", "kf_track"]].drop_duplicates("k"), on="k", how="inner").merge(st[st.source == "observed"][["kf_track", "scan", "x_odom", "y_odom"]], on=["kf_track", "scan"], how="inner")
    out = {}
    for t, g in j.sort_values("t_ns").groupby("trk"):
        tt = g.t_ns.values.astype(np.int64); keep = np.r_[True, np.diff(tt) > 0]; out[int(t)] = (tt[keep], g[["x_odom", "y_odom"]].values[keep])
    return out
