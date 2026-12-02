"""Stage 2 gate checks for the hybrid (random init is enough: these are graph/mask properties)."""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import numpy as np, tensorflow as tf
from common import load_store, split_indices
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
from ours.encoder.data import make_batch, scale
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
from ours.encoder.model import HybridVAE

st = load_store(); sp = split_indices(st); s = scale(); m = HybridVAE()
idx = sp["dev"][:8]
raw = make_batch(st, idx, s); b = {k: tf.constant(v) for k, v in raw.items()}
mu, lv, nv = m.encode(b); mu, nv = mu.numpy(), nv.numpy()
print("1 finite:", bool(np.isfinite(mu).all() and np.isfinite(lv.numpy()).all()), "| node_valid real people only:", bool((nv[:, 1:] == raw["person_valid"]).all()))

# 2 robot K/V mask: garbage in an invalid robot key must not matter; all-invalid keys bypass the block exactly
h = tf.random.normal([2, 3, 20, 128]); tok = tf.random.normal([2, 20, 128]); kv = np.ones((2, 20), bool); kv[0, 10:] = False
o1 = m.ctx(h, tok, tf.constant(kv)).numpy(); tok2 = tok.numpy().copy(); tok2[0, 10:] += 100.0
o2 = m.ctx(h, tf.constant(tok2), tf.constant(kv)).numpy()
print("2a masked robot keys ignored: max diff", float(np.abs(o1 - o2).max()))
none = np.zeros((2, 20), bool); ob = m.ctx(h, tok, tf.constant(none)).numpy()
print("2b no valid robot key -> block bypassed, output == incoming human tokens: max diff", float(np.abs(ob - h.numpy()).max()),
      "| with keys the block does change them:", float(np.abs(o1 - h.numpy()).max()) > 1e-3)

# 3 human permutation only permutes outputs; 4 padded agents leave real people unchanged
A = raw["person_valid"].shape[1]; perm = np.random.default_rng(0).permutation(A)
pp = {k: (tf.constant(v[:, perm]) if k in ("agents/position", "agents/orientation", "time_s", "step_valid", "person_valid") else b[k]) for k, v in raw.items()}
pp["edge_target"] = b["edge_target"]
mup, _, _ = m.encode(pp); mup = mup.numpy()
d = np.abs(mup[:, 1:] - mu[:, 1:][:, perm])[raw["person_valid"][:, perm]].max()
print("3 permutation: human latents max diff", float(d), "| robot latent diff", float(np.abs(mup[:, 0] - mu[:, 0]).max()))
big = make_batch(st, idx, s); A2 = 21
def padto(v, fill):
    if v.ndim < 2 or v.shape[1] != A: return v
    pad = np.full((v.shape[0], A2 - A) + v.shape[2:], fill, v.dtype); return np.concatenate([v, pad], 1)
bg = {k: tf.constant(padto(v, (0.0 if k == "time_s" else np.nan) if v.dtype.kind == "f" else (False if v.dtype == bool else 0))) for k, v in big.items() if k != "edge_target"}
mub, _, _ = m.encode(bg)
print("4 padded agents (", A, "->", A2, ") change real people by", float(np.abs(mub.numpy()[:, :1 + A] - mu)[nv].max()))

# 5 robot latent depends on robot only: change human positions, robot latent unchanged
b5 = dict(b); b5["agents/position"] = b["agents/position"] + 1.0
mu5, _, _ = m.encode(b5)
print("5 robot latent vs human change:", float(np.abs(mu5.numpy()[:, 0] - mu[:, 0]).max()), "| human latent moves:", float(np.abs(mu5.numpy()[:, 1:] - mu[:, 1:]).max()))

# 6 reconstruction gradients reach every trainable module
with tf.GradientTape(persistent=True) as g:
    (tot, _, _), _ = m(b, training=True)
for name, mod in (("human backbone", m.human), ("robot encoder", m.robot), ("robot cross-attn", m.ctx), ("human heads", [m.mu_h, m.lv_h]), ("robot heads", [m.mu_r, m.lv_r]), ("decoder", m.dec)):
    vs = mod.trainable_variables if hasattr(mod, "trainable_variables") else sum([x.trainable_variables for x in mod], [])
    gr = g.gradient(tot, vs)
    print(f"6 gradient {name:17s}: {sum(x is not None and float(tf.reduce_max(tf.abs(tf.convert_to_tensor(x)))) > 0 for x in gr)}/{len(vs)} variables non-zero")
