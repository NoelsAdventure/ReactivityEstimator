"""Gate checks for the HST backbone adapter on real STARS windows (finite, masks, permutation, time, skeleton path)."""
import numpy as np
import tensorflow as tf

import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
from ours.encoder.backbone import HumanBackbone, make_params

from pathlib import Path
z = np.load(Path(__file__).resolve().parents[2] / "datasets/scand_stars_aligned/v1_stage2/stage2_v1.npz")
T = z["pos"].shape[2]
idx = np.where(z["skel_tier"].max(1) >= 3)[0][:6].tolist() + list(range(6))
B = len(idx)
pos, th, pv = z["pos"][idx], z["pos"][idx][..., 2:3], z["pos_valid"][idx]
xy = np.where(pv[..., None], pos[..., :2], np.nan)
position = np.concatenate([xy, np.where(pv[..., None], 0.0, np.nan)], -1).astype(np.float32)          # x, y, z=0
orientation = np.where(pv[..., None], th, np.nan).astype(np.float32)
skel = np.where((z["skel_tier"][idx] >= 3)[..., None, None] & z["skel_obs"][idx][..., None], z["skel"][idx], np.nan).astype(np.float32)
t = np.repeat(z["t_s"][idx][:, None, :], pos.shape[1], 1).astype(np.float32)
batch = {"agents/position": position, "agents/orientation": orientation, "agents/keypoints": skel, "time_s": t}
params = make_params(T)
model = HumanBackbone(params)
h, out = model({k: tf.constant(v) for k, v in batch.items()}, training=False)
h = h.numpy()
print("batch", B, "agents", pos.shape[1], "hidden", h.shape, "| finite:", bool(np.isfinite(h).all()))
print("people with skeleton rows in batch:", int((np.isfinite(skel).any((2, 3))).sum()), "| params:", sum(int(np.prod(v.shape)) for v in model.trainable_variables))

# 1 permutation of agents only permutes outputs
perm = np.random.default_rng(0).permutation(pos.shape[1])
hp, _ = model({k: tf.constant(v[:, perm]) for k, v in batch.items() if k != "time_s"} | {"time_s": tf.constant(t[:, perm])}, training=False)
valid = z["person_valid"][idx]
d = np.abs(hp.numpy() - h[:, perm])[valid[:, perm]].max()
print("1 permutation equivariance max abs diff on real people:", float(d))

# 2 changing only skeleton values (with the same masks) changes the hidden vectors of people that have skeletons
b2 = dict(batch); sk2 = skel.copy(); m = np.isfinite(sk2); sk2[m] = sk2[m] + 0.5
b2["agents/keypoints"] = sk2
h2, _ = model({k: tf.constant(v) for k, v in b2.items()}, training=False)
has = np.isfinite(skel).any((2, 3))
print("2 skeleton values change hidden vectors of people with skeletons:", float(np.abs(h2.numpy() - h)[has].max()),
      "| people without skeleton, change:", float(np.abs(h2.numpy() - h)[valid & ~has].max()) if (valid & ~has).any() else "n/a")

# 3 elapsed time matters: stretch the timing and the outputs move
b3 = dict(batch); b3["time_s"] = t * 1.5
h3, _ = model({k: tf.constant(v) for k, v in b3.items()}, training=False)
print("3 stretching elapsed time by 1.5 changes hidden vectors by:", float(np.abs(h3.numpy() - h)[valid].max()))

# 4 all-missing skeleton and padded agents stay finite; padded agents do not change real people
b4 = dict(batch); b4["agents/keypoints"] = np.full_like(skel, np.nan)
h4, _ = model({k: tf.constant(v) for k, v in b4.items()}, training=False)
print("4 all-missing skeleton finite:", bool(np.isfinite(h4.numpy()).all()))
b5 = {k: v.copy() for k, v in batch.items()}
extra = {k: np.concatenate([v, np.full_like(v[:, :3], np.nan) if k != "time_s" else v[:, :3]], 1) for k, v in b5.items()}
h5, _ = model({k: tf.constant(v) for k, v in extra.items()}, training=False)
print("5 adding 3 padded agents changes real people by:", float(np.abs(h5.numpy()[:, :pos.shape[1]] - h)[valid].max()))
