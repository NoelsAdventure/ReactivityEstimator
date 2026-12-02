"""Stage 2 hybrid, part 2: robot context, Gaussian readouts, STARS-equivalent decoder and loss (TensorFlow, one differentiable graph).

Graph (plan 2.1): human backbone (ours.encoder.backbone.HumanBackbone, HST up to the two self-attention blocks)
  -> RobotContextCrossAttn (humans query robot tokens, valid-key mask, whole-block bypass when no robot key is valid)
  -> masked temporal mean over valid steps -> separate mu / logvar heads (humans)
robot tokens: separate HST feature/time encoders on a singleton robot axis (position + heading only) -> [B,T,128];
  masked mean over valid tokens -> separate mu / logvar heads (robot).
Decoder = stars/src/models/unified_gnn_vae_v1.py UnifiedGNNDecoder, SNSB path: Linear(latent,H)+ReLU on every node latent, then for each
directed edge MLP([h_src | h_dst | type_emb]) -> T*8 with a 3-row edge-type embedding (robot->person, person->robot, person->person).
Loss = STARS SNSB compute_loss: edge MSE per edge type (mean over that type's valid edges, T and 8 channels), weights 3 / 3 / 0.5
normalised by their sum, + beta * KL averaged over all valid nodes and latent dims. No raw feature reaches the decoder or probe.
"""

import tensorflow as tf

from human_scene_transformer.model import agent_feature_encoder as afe, attention, preprocess

from .backbone import Encoder, HumanBackbone, make_params

LATENT, DEC_H, EDGE_W = 128, 256, (3.0, 3.0, 0.5)


class RobotEncoder(tf.keras.Model):
    """Robot motion only: position + heading encoders, learned feature fusion, singleton agent axis. Tokens [B,T,D]."""

    def __init__(self, params):
        super().__init__()
        self.pre = preprocess.PreprocessLayer(params)
        self.enc = Encoder(params)

    def call(self, robot, training=False):
        b = {k: v[:, None] for k, v in robot.items()}  # [B,1,T,...]
        is_hidden = tf.zeros_like(b["agents/position"][..., :1], dtype=tf.bool)
        x = self.enc(self.pre(b, is_hidden=is_hidden), training=training)
        return x["hidden_vecs"][:, 0]


class RobotContextCrossAttn(attention.SceneNonMultimodalCrossAttnTransformerLayer):
    """Upstream layer's math with a valid-key mask; samples with no valid robot key skip the whole block (no fabricated context)."""

    def call(self, hidden, tokens, key_valid, training=None):
        a, t = hidden.shape[1], hidden.shape[2]
        ctx = tf.tile(tokens[:, None, None], [1, a, t, 1, 1])
        mask = tf.cast(key_valid[:, None, None, None, :], tf.bool)  # [b,1,1,1,Lr] broadcast over agents/time/the single query
        attn_out, _ = self.attn_layer(query=hidden[..., None, :], key=ctx, value=ctx, attention_mask=mask, return_attention_scores=True)
        out = self.attn_dropout(attn_out, training=training)[..., 0, :]
        h = self.attn_ln(out + hidden)
        h = self.ff_layer2(self.ff_layer1(h))
        h = self.ff_ln(self.ff_dropout(h, training=training) + h)
        has_key = tf.reduce_any(key_valid, -1)[:, None, None, None]
        return tf.where(has_key, h, hidden)


class Decoder(tf.keras.Model):
    def __init__(self, T=20, hidden=DEC_H):
        super().__init__()
        self.T = T
        self.pre = tf.keras.layers.Dense(hidden, activation="relu")
        self.type_emb = tf.keras.layers.Embedding(3, hidden)
        self.l1 = tf.keras.layers.Dense(hidden, activation="relu")
        self.l2 = tf.keras.layers.Dense(T * 8)

    def call(self, z):
        """z [B,N,L] node latents (node 0 robot). Returns recon [B,N,N,T,8] for every ordered pair (i -> j) and the type index [N,N]."""
        B, N = tf.shape(z)[0], z.shape[1]
        h = self.pre(z)
        hs = tf.tile(h[:, :, None], [1, 1, N, 1])
        hd = tf.tile(h[:, None, :], [1, N, 1, 1])
        ii, jj = tf.meshgrid(tf.range(N), tf.range(N), indexing="ij")
        typ = tf.where(ii == 0, 0, tf.where(jj == 0, 1, 2))  # robot->person 0, person->robot 1, person->person 2
        te = tf.tile(self.type_emb(typ)[None], [B, 1, 1, 1])
        out = self.l2(self.l1(tf.concat([hs, hd, te], -1)))
        return tf.reshape(out, [B, N, N, self.T, 8]), typ


def stars_loss(recon, typ, target, pair_valid, mu, logvar, node_valid, beta, tmask=None):
    """STARS SNSB loss on dense tensors. pair_valid [B,N,N] (both endpoints real, i != j); node_valid [B,N]."""
    se = tf.square(recon - target)  # [B,N,N,T,8]
    if tmask is None: sq = tf.reduce_mean(se, [-1, -2])  # [B,N,N] mean over T and channels
    else:  # tmask [B,N,N,T,8]: entries with a real target (both endpoints observed; the step-difference channels need both rows); identical to the plain mean when every row is observed
        mt = tf.cast(tmask, se.dtype); cnt = tf.reduce_sum(mt, [-1, -2]); sq = tf.reduce_sum(se * mt, [-1, -2]) / tf.maximum(cnt, 1.0); pair_valid = pair_valid & (cnt > 0)
    per = []
    for k, w in enumerate(EDGE_W):
        m = tf.cast(pair_valid & (typ[None] == k), tf.float32)
        per.append((tf.reduce_sum(sq * m) / tf.maximum(tf.reduce_sum(m), 1.0), w, tf.reduce_sum(m) > 0))
    num = tf.add_n([tf.where(ok, w * v, 0.0) for v, w, ok in per])
    den = tf.add_n([tf.where(ok, w, 0.0) for v, w, ok in per])
    rec = num / tf.maximum(den, 1e-8)
    nv = tf.cast(node_valid, tf.float32)[..., None]
    kl_el = -0.5 * (1 + logvar - tf.square(mu) - tf.exp(logvar))
    kl = tf.reduce_sum(kl_el * nv) / (tf.reduce_sum(nv) * mu.shape[-1])
    return rec + beta * kl, rec, kl


class HybridVAE(tf.keras.Model):
    def __init__(self, T=20, hidden=128, drop=0.1, latent=LATENT, robot_ctx=True, skeleton=False, cue_w=0.0, head=False, cuevec=False):
        super().__init__()
        self.robot_ctx = robot_ctx
        hp = make_params(T, use_skeleton=skeleton, use_head=head, use_cuevec=cuevec, hidden=hidden, drop=drop)
        rp = make_params(T, use_skeleton=False, hidden=hidden, drop=drop)
        self.human = HumanBackbone(hp)
        self.robot = RobotEncoder(rp)
        self.ctx = RobotContextCrossAttn(num_heads=4, hidden_size=hidden, drop_prob=drop, ff_dim=hidden) if robot_ctx else None  # ablation: no robot context
        self.mu_h, self.lv_h = tf.keras.layers.Dense(latent), tf.keras.layers.Dense(latent)
        self.mu_r, self.lv_r = tf.keras.layers.Dense(latent), tf.keras.layers.Dense(latent)
        self.dec = Decoder(T)
        self.cue_w = cue_w; self.T = T  # auxiliary head/body-direction prediction from each person's latent (0 = off, baseline unchanged)
        self.cue_head = tf.keras.Sequential([tf.keras.layers.Dense(128, activation="relu"), tf.keras.layers.Dense(T * 4)]) if cue_w > 0 else None
        self.cue_last = tf.Variable(0.0, trainable=False) if cue_w > 0 else None  # only with the aux loss, so baseline checkpoints keep their layout

    def encode(self, b, training=False):
        """b: dict of agents/position [B,A,T,3], agents/orientation [B,A,T,1], time_s [B,A,T] (NaN = missing); robot/position [B,T,3],
        robot/orientation [B,T,1], robot/time_s [B,T]; step_valid [B,A,T]; person_valid [B,A]; robot_valid [B,T]."""
        h, _ = self.human({k: b[k] for k in ("agents/position", "agents/orientation", "time_s", "agents/keypoints", "agents/gaze", "agents/cuevec") if k in b}, training=training)
        tok = self.robot({"agents/position": b["robot/position"], "agents/orientation": b["robot/orientation"], "time_s": b["robot/time_s"]}, training=training)
        if self.ctx is not None:
            h = self.ctx(h, tok, b["robot_valid"], training=training)
        hv = b["step_valid"] & b["person_valid"][..., None]
        pooled = tf.reduce_sum(h * tf.cast(hv, h.dtype)[..., None], 2) / tf.maximum(tf.reduce_sum(tf.cast(hv, h.dtype), 2)[..., None], 1.0)
        has_h = tf.reduce_any(hv, -1)
        rv = tf.cast(b["robot_valid"], tok.dtype)
        rpool = tf.reduce_sum(tok * rv[..., None], 1) / tf.maximum(tf.reduce_sum(rv, 1)[:, None], 1.0)
        has_r = tf.reduce_any(b["robot_valid"], -1)
        mu = tf.concat([self.mu_r(rpool)[:, None], self.mu_h(pooled)], 1)
        lv = tf.concat([self.lv_r(rpool)[:, None], self.lv_h(pooled)], 1)
        node_valid = tf.concat([has_r[:, None], has_h & b["person_valid"]], 1)
        return mu, lv, node_valid

    def call(self, b, training=False, beta=0.1):
        mu, lv, nv = self.encode(b, training)
        z = mu + tf.random.normal(tf.shape(mu)) * tf.exp(0.5 * lv) if training else mu
        recon, typ = self.dec(z)
        N = mu.shape[1]
        pair = nv[:, :, None] & nv[:, None, :] & ~tf.eye(N, dtype=tf.bool)[None]
        total, rec, kl = stars_loss(recon, typ, b["edge_target"], pair, mu, lv, nv, beta, b.get("edge_tmask"))
        if self.cue_head is not None and "cue_target" in b:
            bsz, a = tf.shape(z)[0], tf.shape(z)[1] - 1
            pred = tf.reshape(self.cue_head(z[:, 1:]), [bsz, a, self.T, 4]); mm = tf.cast(tf.repeat(b["cue_mask"], 2, axis=-1), tf.float32)
            cue = tf.reduce_sum(tf.square(pred - b["cue_target"]) * mm) / tf.maximum(tf.reduce_sum(mm), 1.0)
            total = total + self.cue_w * cue; self.cue_last.assign(cue)
        return (total, rec, kl), (mu, lv, nv)
