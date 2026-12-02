"""Stage 2 hybrid, part 1: the HST human backbone cut before mode induction, on STARS-window inputs.

Pinned upstream: human-scene-transformer f60bc7f. Reused unchanged: PreprocessLayer, AgentPositionEncoder,
Agent2DOrientationEncoder, AgentKeypointsEncoder, FeatureAttnAgentEncoderLearnedLayer, AgentSelfAlignmentLayer,
SelfAttnTransformerLayer (x2). Adapters (marked NEW in source_map.md):
  * ElapsedTimeEncoder replaces AgentTemporalEncoder: HST embeds the step INDEX; here the embedding input is measured elapsed
    seconds divided by a reference spacing, so a uniform grid at that spacing gives exactly HST's embedding and irregular
    windows keep their real timing.
  * z = 0 is supplied as the third position coordinate (the encoder expects xyz; STARS positions are planar).
  * Missing values are NaN in the inputs so PreprocessLayer records has_data correctly. An unavailable skeleton must stay NaN.
Config follows config/jrdb/model_params.gin: width 128, 4 heads, feed-forward 128, dropout 0.1.
"""

import tensorflow as tf

from human_scene_transformer.model import agent_encoder, agent_feature_encoder as afe, agent_self_alignment, attention, preprocess
from human_scene_transformer.model.model_params import ModelParams

REF_DT = 0.2569  # median measured row spacing of the matched STARS windows (s)


class ElapsedTimeEncoder(afe.AgentTemporalEncoder):
    """AgentTemporalEncoder with measured elapsed time in reference-step units instead of the step index."""

    def _get_temporal_embedding(self, input_batch):
        t = input_batch["time_s"] / REF_DT  # [b, a, t]
        return self.embedding_layer(t[..., tf.newaxis])


class Encoder(agent_encoder.FeatureAttnAgentEncoderLearnedLayer):
    def __init__(self, params):
        super().__init__(params)
        old = self.agent_feature_embedding_layers[-1]
        new = ElapsedTimeEncoder(old.key, params.hidden_size - 8, params)
        self.agent_feature_embedding_layers[-1] = new


def make_params(num_steps, use_skeleton=True, hidden=128, heads=4, ff=128, drop=0.1, use_head=False, use_cuevec=False):
    cfg = {"agents/position": afe.AgentPositionEncoder, "agents/orientation": afe.Agent2DOrientationEncoder}
    if use_skeleton:
        cfg["agents/keypoints"] = afe.AgentKeypointsEncoder
    if use_head:
        cfg["agents/gaze"] = afe.AgentHeadOrientationEncoder  # HST's head-orientation encoder (JRDB pipeline feeds the ear-derived angle under this key); here [cos, sin] of the head yaw
    if use_cuevec:
        cfg["agents/cuevec"] = afe.AgentHeadOrientationEncoder  # the same per-step dense encoder (it accepts any number of features) fed the 10 derived cue features of the person, repeated over the steps
    return ModelParams(agents_feature_config=cfg, hidden_size=hidden, feature_embedding_size=hidden, transformer_ff_dim=ff,
                       num_heads=heads, drop_prob=drop, mask_style="has_historic_data", num_steps=num_steps, num_history_steps=num_steps - 1)


class HumanBackbone(tf.keras.Model):
    """Preprocess -> feature encoders + feature attention -> self-alignment -> two full agent-time self-attention blocks."""

    def __init__(self, params):
        super().__init__()
        self.params = params
        self.pre = preprocess.PreprocessLayer(params)
        self.enc = Encoder(params)
        self.align = agent_self_alignment.AgentSelfAlignmentLayer(
            hidden_size=params.hidden_size, ff_dim=params.transformer_ff_dim, num_heads=params.num_heads, mask_style="has_data")
        self.blocks = [attention.SelfAttnTransformerLayer(
            hidden_size=params.hidden_size, ff_dim=params.transformer_ff_dim, num_heads=params.num_heads, drop_prob=params.drop_prob,
            mask_style=params.mask_style, flatten=True, multimodality_induced=False) for _ in range(2)]

    def call(self, batch, training=False):
        pos = batch["agents/position"]
        # explicit all-false is_hidden: the primary run hides nothing; natural missingness stays in has_data
        is_hidden = tf.zeros_like(pos[..., :1], dtype=tf.bool)
        x = self.pre(batch, is_hidden=is_hidden)
        x = self.enc(x, training=training)
        x = self.align(x)
        for b in self.blocks:
            x = b(x, training=training)
        return x["hidden_vecs"], x
