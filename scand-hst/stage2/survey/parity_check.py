"""Parity fixture, TensorFlow side: load the PyTorch decoder weights into ours.encoder.model.Decoder and compare recon-loss pieces, KL and total."""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import numpy as np, tensorflow as tf
from common import OUT, load_store
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
from ours.encoder.data import edge_targets
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
from ours.encoder.model import Decoder, stars_loss

f = np.load(OUT / "parity_fixture.npz"); st = load_store()
idx, n = f["idx"], f["n"]; B, A = len(idx), int(n.max())
def dense(r, by):
    out = np.zeros((B, 1 + A, r.shape[1]), np.float32); out[:, 0] = r; o = 0
    for b, k in enumerate(n): out[b, 1:1 + k] = by[o:o + k]; o += k
    return out
z, mu, lv = dense(f["z_robot"], f["z_by"]), dense(f["mu_robot"], f["mu_by"]), dense(f["lv_robot"], f["lv_by"])
nv = np.zeros((B, 1 + A), bool); nv[:, 0] = True
for b, k in enumerate(n): nv[b, 1:1 + k] = True
pv = nv[:, 1:]
e, _, pair = edge_targets(st["robot"][idx], st["pos"][idx][:, :A], pv)
dec = Decoder(); dec(tf.zeros([1, 3, 128]))
W = lambda k: f["w_" + k]
dec.pre.set_weights([W("pre_decode_0_weight").T, W("pre_decode_0_bias")])
dec.type_emb.set_weights([W("edge_type_embed_weight")])
dec.l1.set_weights([W("edge_decoders_snsb_mlp_0_weight").T, W("edge_decoders_snsb_mlp_0_bias")])
dec.l2.set_weights([W("edge_decoders_snsb_mlp_2_weight").T, W("edge_decoders_snsb_mlp_2_bias")])
recon, typ = dec(tf.constant(z))
tot, rec, kl = stars_loss(recon, typ, tf.constant(e), tf.constant(pair), tf.constant(mu), tf.constant(lv), tf.constant(nv), 0.1)
sq = tf.reduce_mean(tf.square(recon - e), [-1, -2]).numpy()
per = [float((sq * (pair & (typ.numpy()[None] == k))).sum() / (pair & (typ.numpy()[None] == k)).sum()) for k in range(3)]
for name, a, b in (("total", float(tot), float(f["total"])), ("recon", float(rec), float(f["rec"])), ("kl", float(kl), float(f["kl"])),
                   ("mse r->p", per[0], float(f["per_r_b"])), ("mse p->r", per[1], float(f["per_b_r"])), ("mse p->p", per[2], float(f["per_b_b"]))):
    print(f"{name:9s} tf {a:.6f} torch {b:.6f} rel.diff {abs(a - b) / abs(b):.2e}")
