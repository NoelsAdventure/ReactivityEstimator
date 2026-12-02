"""Mechanism checks for aci_attn_tf.py on real batches (weights of hybrid_fc_s0 where they load). Not experimental results.
Run: source stage2/env.sh; cd scand-hst; S2_STORE=.../v1_stage2_fc/stage2_v1.npz S2_OUT=.../v1_stage2_fc/stage2a S2_T=32 python stage2/aci/aci_attn_tf_check.py"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import sys
sys.path.insert(0, "stage2")
import numpy as np, tensorflow as tf
for g in tf.config.list_physical_devices("GPU"): tf.config.experimental.set_memory_growth(g, True)
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
from ours.encoder.model import HybridVAE
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
from ours.encoder.data import make_batch, scale
from common import load_store, split_indices, OUT
import aci_attn_tf as AT
st = load_store(); sp = split_indices(st); s = scale(); idx = sp["dev"][:24]; ok = []
def check(n, c, info=""): ok.append(bool(c)); print(("PASS " if c else "FAIL ") + n, info)
b = {k: tf.constant(v) for k, v in make_batch(st, idx, s).items()}; A = b["agents/position"].shape[1]
base = HybridVAE(T=32); base(b, training=False); base.load_weights(str(OUT / "hybrid_fc_s0/best.weights.h5"))
gm = AT.GatedHybridVAE(T=32); gm(b, training=False); gm.set_weights(base.get_weights())
mu0 = base.encode(b)[0].numpy(); mu1 = gm.encode(b)[0].numpy()
check("gated model, no bias, obs_only off == original HybridVAE", np.allclose(mu0, mu1, atol=1e-6), f"max diff {np.abs(mu0 - mu1).max():.2e}")
bz = dict(b, fc_kbias=tf.zeros((len(idx), A, 32))); mu2 = gm.encode(bz)[0].numpy()
check("zero bias == no bias", np.allclose(mu1, mu2, atol=1e-5), f"max diff {np.abs(mu1 - mu2).max():.2e}")
q = np.load(OUT.parent / "aci_radii_norm.npz")["q_norm"]; q0 = np.array([1.033, 1.503, 1.89, 2.257, 2.672, 3.059, 3.477, 3.874, 4.317, 4.717, 5.094, 5.44])
kb = AT.hybrid_kbias(q, idx, A, q0); check("bias zero on observed steps, negative on forecast steps of valid people", (kb[:, :, :20] == 0).all() and (kb[b["person_valid"].numpy()][:, 20:] < 0).all())
check("q = q0 gives -log 2", abs(AT.hybrid_kbias(np.ones((1, 21, 12)), [0], 4, 1.0)[0, 0, 25] + np.log(2)) < 1e-6)
def shifted(bb, d):
    p = bb["agents/position"].numpy().copy(); p[:, :, 20:, :2] += d; return dict(bb, **{"agents/position": tf.constant(p)})
go = AT.GatedHybridVAE(T=32, obs_only=True); go(b, training=False); go.set_weights(base.get_weights())
mask = np.zeros((len(idx), A, 32), np.float32); mask[:, :, 20:] = -1e9; bm = dict(b, fc_kbias=tf.constant(mask))
a0, a1 = go.encode(bm)[0].numpy(), go.encode(shifted(bm, 0.7))[0].numpy()
check("obs_only + forecast keys masked: person latents unchanged when forecast rows change", np.allclose(a0[:, 1:], a1[:, 1:], atol=1e-5), f"max diff {np.abs(a0[:, 1:] - a1[:, 1:]).max():.2e}")
c0, c1 = go.encode(b)[0].numpy(), go.encode(shifted(b, 0.7))[0].numpy()
check("obs_only, forecast attended: latents change with the forecast (attention path open)", np.abs(c0[:, 1:] - c1[:, 1:]).max() > 1e-3, f"max diff {np.abs(c0[:, 1:] - c1[:, 1:]).max():.2e}")
bs_ = dict(b, fc_kbias=tf.constant(np.where(mask < 0, -2.0, 0.0).astype(np.float32)))
e0, e1 = go.encode(bs_)[0].numpy(), go.encode(shifted(bs_, 0.7))[0].numpy()
check("obs_only: stronger penalty -> smaller forecast influence", np.abs(e0[:, 1:] - e1[:, 1:]).mean() < np.abs(c0[:, 1:] - c1[:, 1:]).mean(), f"mean |d| bias 0 {np.abs(c0[:, 1:] - c1[:, 1:]).mean():.3f}, bias -2 {np.abs(e0[:, 1:] - e1[:, 1:]).mean():.3f}")
p0, p1 = gm.encode(bm)[0].numpy(), gm.encode(shifted(bm, 0.7))[0].numpy()
check("without obs_only the leak exists (pooling over forecast rows)", np.abs(p0[:, 1:] - p1[:, 1:]).max() > 1e-3, f"max diff {np.abs(p0[:, 1:] - p1[:, 1:]).max():.2e}")
check("bias cleared after encode", gm.human.align.attn_layer._kbias is None and all(bk.attn_layer._kbias is None for bk in gm.human.blocks))
print(f"{sum(ok)}/{len(ok)} checks passed")
