"""ACI-weighted forecast attention for the STARS temporal edge Transformer (our proposed extension; not part of STARS).

Bias on attention KEYS only, added to the logits before softmax and broadcast over queries and heads:
    b[k] = 0                      observed time step (rows 0..T_OBS-1)
    b[k] = -log1p(q[k] / q0)      forecast time step, q[k] = issued ACI radius (m) of that token's horizon
i.e. each forecast key's unnormalised weight is multiplied by 1 / (1 + q/q0). Raw coordinates and reconstruction targets are unchanged.

Radius -> edge token mapping (fixed for every run):
  robot->person, person->robot edges: the person's radius (the robot's forecast rows are a constant-velocity path used as fixed context;
                                       its uncertainty is not modelled);
  person->person edges: q_i + q_j at the same horizon (triangle-inequality scale; does not inherit 90% coverage). The radius is a positional
  scale; applying it to a whole SE(2) relation token is a token-level reliability heuristic, not a calibrated bound on heading channels.
Disabled (no bias attached) -> the original TemporalEdgeEncoder code path. Same parameters, so state dicts are interchangeable.
"""
import types
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "stars/src"))
from models import unified_gnn_vae_v1 as U  # noqa: E402

T_OBS = 20


def key_bias(q, q0, n_obs=T_OBS):
    """q [E, H] non-negative finite radii (m) of the forecast tokens; q0 scalar or [H] (per forecast step); returns [E, n_obs + H] float32 additive key bias."""
    if not torch.is_tensor(q): q = torch.as_tensor(q)
    q0 = np.asarray(q0, np.float64)   # scalar (one q0 for every horizon) or [H] (one q0 per forecast step)
    if (q0 <= 0).any() or not np.isfinite(q0).all(): raise ValueError(f"q0 must be positive and finite, got {q0}")
    if not torch.isfinite(q).all(): raise ValueError("non-finite radius (use the calibration fallback before calling)")
    if (q < 0).any(): raise ValueError("negative radius")
    b = -torch.log1p(q.double() / torch.as_tensor(q0, dtype=torch.float64, device=q.device)).float()
    return torch.cat([torch.zeros(q.shape[0], n_obs, dtype=b.dtype, device=b.device), b], 1)


class GatedTemporalEdgeEncoder(U.TemporalEdgeEncoder):
    """TemporalEdgeEncoder that accepts an optional additive key bias [E, T]. obs_pool=True: the edge embedding is the mean over the T_OBS
    observed tokens only (forecast tokens can then influence it only through attention, i.e. through the penalised keys)."""
    obs_pool = False

    def forward(self, edge_attr, key_bias=None, return_attn=False):
        if key_bias is None and not return_attn and not self.obs_pool:
            return super().forward(edge_attr)
        x = self.input_proj(edge_attr) + self.pos_embed
        E, T = edge_attr.shape[:2]; nh = self.transformer.layers[0].self_attn.num_heads
        mask = None
        if key_bias is not None:
            if key_bias.shape != (E, T): raise ValueError(f"key_bias shape {tuple(key_bias.shape)} != {(E, T)}")
            mask = key_bias.to(x.dtype)[:, None, None, :].expand(E, nh, T, T).reshape(E * nh, T, T)   # same bias for every query and head
        attns = []
        # PyTorch's eval-mode fast path (fused encoder layer) mishandles a per-head [E*heads, T, T] float mask (eval output differed from the
        # train-mode output by up to 0.46 with dropout 0, torch 2.14.1). Force the standard path while the bias is applied, then restore.
        fp = torch.backends.mha.get_fastpath_enabled(); torch.backends.mha.set_fastpath_enabled(False)
        try:
            for layer in self.transformer.layers:
                if return_attn:
                    sa = layer.self_attn; h = x
                    _, w = sa(h, h, h, attn_mask=mask, need_weights=True, average_attn_weights=False); attns.append(w)
                x = layer(x, src_mask=mask)
        finally:
            torch.backends.mha.set_fastpath_enabled(fp)
        if self.transformer.norm is not None: x = self.transformer.norm(x)
        out = x[:, :T_OBS].mean(dim=1) if self.obs_pool else x.mean(dim=1)
        return (out, attns) if return_attn else out


def _encode_edges_gated(self, data, dataset_key):
    """Copy of UnifiedGNNEncoder._encode_edges that passes data[et].edge_kbias (if present) to the edge encoder."""
    device = data["robot"].x.device if hasattr(data["robot"], "x") and data["robot"].x is not None else self.snsb_robot_embed.device
    edge_index_dict, edge_feat_dict = {}, {}
    for et in U.EDGE_TYPES:
        if not U._has_edge_store(data, et): continue
        ei, ea = data[et].edge_index, data[et].edge_attr
        if ei.shape[1] == 0: continue
        kb = getattr(data[et], "edge_kbias", None)
        type_emb = self.edge_type_embed(U._edge_type_idx(et, device))
        edge_index_dict[et] = ei
        edge_feat_dict[et] = self.edge_encoders[dataset_key](ea, key_bias=kb) + type_emb
    return edge_index_dict, edge_feat_dict


def _mean_edge_attr_obs(self, data, specs, num_nodes, device):
    """UnifiedGNNEncoder._mean_edge_attr_for_nodes over the T_OBS observed rows only: node starting features no longer see the forecast rows
    (the original averages all T rows, a path that bypasses the temporal attention and so the forecast penalty)."""
    pos = torch.zeros(num_nodes, U.EDGE_FEATURE_DIM, device=device); counts = torch.zeros(num_nodes, 1, device=device)
    for et, node_axis in specs:
        if not U._has_edge_store(data, et) or not hasattr(data[et], "edge_attr"): continue
        ea = data[et].edge_attr
        if ea.numel() == 0: continue
        idx = data[et].edge_index[node_axis]; feat = ea[:, :T_OBS].mean(dim=1)
        pos.scatter_add_(0, idx.unsqueeze(1).expand(-1, U.EDGE_FEATURE_DIM), feat); counts.scatter_add_(0, idx.unsqueeze(1), torch.ones(len(idx), 1, device=device))
    return pos / counts.clamp(min=1)


def make_gated(model, obs_only=False):
    """Swap the SNSB edge encoder for the gated subclass (weights kept) and route edge_kbias through the encoder.
    obs_only=True closes the two forecast paths that bypass the temporal attention: node starting features and edge pooling use the observed
    rows only. Forecast information then reaches the latent only when observed tokens attend to forecast tokens (the penalised keys)."""
    old = model.encoder.edge_encoders["snsb"]
    new = GatedTemporalEdgeEncoder(old.input_proj.out_features, old.num_timesteps, n_heads=old.transformer.layers[0].self_attn.num_heads,
                                   n_layers=len(old.transformer.layers), ff_dim=old.transformer.layers[0].linear1.out_features,
                                   dropout=old.transformer.layers[0].dropout.p).to(next(old.parameters()).device)
    new.load_state_dict(old.state_dict()); model.encoder.edge_encoders["snsb"] = new
    model.encoder._encode_edges = types.MethodType(_encode_edges_gated, model.encoder)
    if obs_only:
        new.obs_pool = True; model.encoder._mean_edge_attr_for_nodes = types.MethodType(_mean_edge_attr_obs, model.encoder)
    return model


def edge_radii(qp, pairs, et_idx):
    """qp [n, H] radii of the n people of one episode (slot order); pairs = list of (a, c) node ids as in stars_run.make_batch (0 = robot,
    people 1..n). et_idx 0 = robot->person (use c), 1 = person->robot (use a), 2 = person->person (q_a + q_c). Returns [len(pairs), H]."""
    if et_idx == 0: return np.stack([qp[c - 1] for _, c in pairs])
    if et_idx == 1: return np.stack([qp[a - 1] for a, _ in pairs])
    return np.stack([qp[a - 1] + qp[c - 1] for a, c in pairs])
