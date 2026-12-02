"""Assemble v1_stage2_fc/stage2_v1.npz (T=32) from the released store + forecast_raw.npz (see hst_forecast_store.py)."""
from pathlib import Path
import numpy as np, os
WS = Path(__file__).resolve().parents[2]; SRC = WS / "datasets/scand_stars_aligned/v1_stage2"; DST = WS / "datasets/scand_stars_aligned/v1_stage2_fc"
z = np.load(SRC / "stage2_v1.npz"); st = {k: z[k] for k in z.files}; f = np.load(DST / "forecast_raw.npz")["fcst"]   # [E,21,12,2]
E, P, T0, K = st["pos"].shape[0], 21, 20, 12; pv = st["person_valid"]
# heading of forecast rows: direction of the predicted step, held below 2 cm
last = st["pos"][:, :, -1]; xy = np.concatenate([last[:, :, None, :2], f], 2)   # [E,P,13,2]
d = np.diff(xy, axis=2); th = np.zeros((E, P, K), np.float32); prev = last[..., 2].copy()
for k in range(K):
    ok = np.linalg.norm(d[:, :, k], axis=-1) >= 0.02
    prev = np.where(ok, np.arctan2(d[:, :, k, 1], d[:, :, k, 0]), prev); th[:, :, k] = prev
ext = np.concatenate([f, th[..., None]], -1); ext[~pv] = np.nan
st["pos"] = np.concatenate([st["pos"], ext.astype(np.float32)], 2)
st["pos_valid"] = np.concatenate([st["pos_valid"], np.repeat(pv[:, :, None], K, 2)], 2)
t = st["t_s"].astype(np.float64); tl = t[:, -1:]; ft = tl + np.arange(1, K + 1)[None] / 3
# robot: constant velocity from its last 1 s (assumption; recorded future not used), heading held
r = st["robot"].astype(np.float64); rf = np.zeros((E, K, 3))
for i in range(E):
    k = np.where(t[i] >= t[i, -1] - 1.0)[0][0]; v = (r[i, -1, :2] - r[i, k, :2]) / max(t[i, -1] - t[i, k], 1e-3)
    rf[i, :, :2] = r[i, -1, :2] + v * (ft[i] - t[i, -1])[:, None]; rf[i, :, 2] = r[i, -1, 2]
st["robot"] = np.concatenate([st["robot"], rf.astype(np.float32)], 1); st["t_s"] = np.concatenate([st["t_s"], ft.astype(np.float32)], 1)
for k in ("skel", "skel_vis", "skel_obs", "skel_tier"): st.pop(k, None)
np.savez_compressed(DST / "stage2_v1.npz", **st)
for n in ("episodes.parquet", "norm_controlled.json", "norm_release.json"):
    p = DST / n
    if not p.exists(): p.symlink_to(SRC / n)
(DST / "stage2a").mkdir(exist_ok=True)
print({k: v.shape for k, v in st.items()})
