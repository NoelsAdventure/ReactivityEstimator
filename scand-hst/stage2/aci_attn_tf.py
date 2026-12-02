"""ACI-weighted forecast attention for the Hybrid (HST-backbone) encoder, TensorFlow. Same idea as aci_attn.py for STARS (our proposed extension).

Key bias b[a, t] = 0 for observed steps (t < T_OBS) and -log1p(q[a, t] / q0[t]) for forecast steps, added to the attention logits before the
softmax in the attention layers whose keys are time steps of the people:
  human self-alignment layer (HumanBackbone.align, each person attends over its own 32 steps; scores [B, A, heads, T, T])
  the two agent x time self-attention blocks (HumanBackbone.blocks, flattened agent-major; scores [B, heads, A*T, A*T])
Feature attention and the robot context cross-attention (keys = features / robot tokens) get no bias.
obs_only=True closes the path that bypasses attention: each person's latent is pooled over the observed steps only (the original pools over
all valid steps, forecast rows included). Forecast information then enters the latent only through the penalised keys.
Without fc_kbias in the batch and obs_only=False the model is the original HybridVAE.
"""
import numpy as np
import tensorflow as tf
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
from ours.encoder.model import HybridVAE

T_OBS = 20
MHA = tf.keras.layers.MultiHeadAttention


class BiasedMHA(MHA):
    """MultiHeadAttention that adds self._kbias (broadcastable to the raw scores) before the masked softmax. No new weights."""
    def _masked_softmax(self, attention_scores, attention_mask=None):
        kb = getattr(self, "_kbias", None)
        if kb is not None: attention_scores = attention_scores + tf.cast(kb, attention_scores.dtype)
        return super()._masked_softmax(attention_scores, attention_mask)


def hybrid_kbias(q, idx, A, q0, T=32):
    """q [E, 21, H] radii (m, slot order), idx episode indices of the batch, A agent bucket, q0 scalar or [H] -> [B, A, T] float32 key bias."""
    qq = q[np.asarray(idx)][:, :A].astype(np.float64); qq = np.nan_to_num(qq, nan=0.0)
    q0 = np.asarray(q0, np.float64)
    if (q0 <= 0).any() or (qq < 0).any() or not np.isfinite(qq).all(): raise ValueError("bad radius or q0")
    b = np.zeros((len(idx), A, T), np.float32); b[:, :, T_OBS:] = -np.log1p(qq / q0)
    return b


class GatedHybridVAE(HybridVAE):
    def __init__(self, *a, obs_only=False, **k):
        super().__init__(*a, **k); self.obs_only = obs_only
        for lay in [self.human.align.attn_layer] + [blk.attn_layer for blk in self.human.blocks]: lay.__class__ = BiasedMHA

    def _set_bias(self, kb):
        al = self.human.align.attn_layer; bl = [blk.attn_layer for blk in self.human.blocks]
        if kb is None:
            al._kbias = None
            for l_ in bl: l_._kbias = None
            return
        B_, A_, T_ = tf.shape(kb)[0], tf.shape(kb)[1], tf.shape(kb)[2]
        al._kbias = kb[:, :, None, None, :]                                   # [B, A, 1, 1, T]  (scores [B, A, heads, Tq, Tk])
        flat = tf.reshape(kb, [B_, 1, 1, A_ * T_])                            # [B, 1, 1, A*T]   (scores [B, heads, A*T, A*T], agent-major)
        for l_ in bl: l_._kbias = flat

    def encode(self, b, training=False):
        self._set_bias(b.get("fc_kbias"))
        try:
            h, _ = self.human({k: b[k] for k in ("agents/position", "agents/orientation", "time_s", "agents/keypoints", "agents/gaze", "agents/cuevec") if k in b}, training=training)
        finally:
            self._set_bias(None)
        tok = self.robot({"agents/position": b["robot/position"], "agents/orientation": b["robot/orientation"], "time_s": b["robot/time_s"]}, training=training)
        if self.ctx is not None: h = self.ctx(h, tok, b["robot_valid"], training=training)
        hv = b["step_valid"] & b["person_valid"][..., None]
        if self.obs_only:
            tmask = tf.range(tf.shape(hv)[-1]) < T_OBS; hv = hv & tmask[None, None, :]
        pooled = tf.reduce_sum(h * tf.cast(hv, h.dtype)[..., None], 2) / tf.maximum(tf.reduce_sum(tf.cast(hv, h.dtype), 2)[..., None], 1.0)
        has_h = tf.reduce_any(hv, -1)
        rv = tf.cast(b["robot_valid"], tok.dtype)
        rpool = tf.reduce_sum(tok * rv[..., None], 1) / tf.maximum(tf.reduce_sum(rv, 1)[:, None], 1.0)
        has_r = tf.reduce_any(b["robot_valid"], -1)
        mu = tf.concat([self.mu_r(rpool)[:, None], self.mu_h(pooled)], 1); lv = tf.concat([self.lv_r(rpool)[:, None], self.lv_h(pooled)], 1)
        node_valid = tf.concat([has_r[:, None], has_h & b["person_valid"]], 1)
        return mu, lv, node_valid
