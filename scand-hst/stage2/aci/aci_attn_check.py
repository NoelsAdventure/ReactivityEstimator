"""Mechanism checks for aci_attn.py (synthetic + one real minibatch with the stars_fc_s0 weights). Not experimental results.
Run: source ~/venvs/scand-hst/bin/activate is NOT the env; STARS runs in the stars container or a torch env:
  S2_STORE=.../v1_stage2_fc/stage2_v1.npz S2_OUT=.../v1_stage2_fc/stage2a S2_T=32 python stage2/aci/aci_attn_check.py"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import math
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(_SELF.parents[1]))
import stars_run as S, aci_attn as AA
from common import load_store, split_indices, OUT, T

torch.manual_seed(0); dev = torch.device("cpu"); ok = []
def check(name, cond, info=""):
    ok.append(bool(cond)); print(("PASS " if cond else "FAIL ") + name, info)

# key bias values
q = torch.tensor([[0.0, 1.0, 2.0, 1e6]]); b = AA.key_bias(q, 1.0, n_obs=3)
check("observed keys get 0", (b[0, :3] == 0).all())
check("q = q0 adds -log 2", abs(b[0, 4].item() + math.log(2)) < 1e-6, b[0, 4].item())
check("q = 0 adds 0", b[0, 3].item() == 0)
check("scale invariance", torch.allclose(AA.key_bias(q * 7, 7.0, 3), b))
check("large radius finite", torch.isfinite(b).all(), b[0, -1].item())
for bad in (torch.tensor([[-1.0]]), torch.tensor([[float("nan")]])):
    try: AA.key_bias(bad, 1.0, 0); check("rejects bad radius", False)
    except ValueError: check("rejects bad radius", True)

# encoder equivalence on random edges
m0 = S.build_model(dev).eval(); sd = {k: v.clone() for k, v in m0.state_dict().items()}
enc0 = m0.encoder.edge_encoders["snsb"]; m1 = AA.make_gated(S.build_model(dev)); m1.load_state_dict(sd); m1.eval(); enc1 = m1.encoder.edge_encoders["snsb"]
x = torch.randn(50, T, 8)
with torch.no_grad():
    y0 = enc0(x); y1 = enc1(x); y2 = enc1(x, key_bias=AA.key_bias(torch.zeros(50, T - 20), 1.0))
check("disabled path == original", torch.equal(y0, y1))
check("q = 0 == ungated (eval, dropout 0)", torch.allclose(y0, y2, atol=1e-5), f"max diff {float((y0 - y2).abs().max()):.2e}")

# attention mechanism at fixed logits: raise one forecast key's radius
qq = torch.full((50, T - 20), 1.0); qh = qq.clone(); qh[:, 5] = 10.0
with torch.no_grad():
    _, a_lo = enc1(x, key_bias=AA.key_bias(qq, 1.0), return_attn=True); _, a_hi = enc1(x, key_bias=AA.key_bias(qh, 1.0), return_attn=True)
k = 20 + 5; w_lo, w_hi = a_lo[0][..., k], a_hi[0][..., k]   # layer 0: same input, so the logits are identical
check("raised radius lowers that key's weight (layer 0, every query/head)", (w_hi < w_lo).all(), f"mean {w_lo.mean():.4f} -> {w_hi.mean():.4f}")
obs_lo, obs_hi = a_lo[0][..., :20].sum(-1), a_hi[0][..., :20].sum(-1)
check("observed share rises when a forecast key is penalised", (obs_hi >= obs_lo - 1e-7).all())
check("attention rows sum to 1", torch.allclose(a_hi[0].sum(-1), torch.ones_like(a_hi[0].sum(-1)), atol=1e-5))

# train mode == eval mode with a NON-zero bias (catches the eval fast-path mask bug)
qb = torch.rand(50, T - 20) * 10; kbb = AA.key_bias(qb, 1.0); enc1.train(); y_tr = enc1(x, key_bias=kbb).detach(); enc1.eval()
with torch.no_grad(): y_ev = enc1(x, key_bias=kbb)
check("train mode == eval mode with non-zero bias (dropout 0)", torch.allclose(y_tr, y_ev, atol=1e-5), f"max diff {float((y_tr - y_ev).abs().max()):.2e}")
check("fast-path flag restored", torch.backends.mha.get_fastpath_enabled())
# reference: manual softmax(QK/sqrt(d) + bias) for layer 0 attention equals the module's weights
sa = enc1.transformer.layers[0].self_attn; h0 = enc1.input_proj(x) + enc1.pos_embed; dm = h0.shape[-1]; nh = sa.num_heads
with torch.no_grad():
    qkv = h0 @ sa.in_proj_weight.T + sa.in_proj_bias; qm, km, _ = qkv.split(dm, -1)
    qm = qm.view(50, T, nh, dm // nh).transpose(1, 2); km = km.view(50, T, nh, dm // nh).transpose(1, 2)
    ref = torch.softmax(qm @ km.transpose(-1, -2) / math.sqrt(dm // nh) + kbb[:, None, None, :], -1)
    _, aw = enc1(x, key_bias=kbb, return_attn=True)
check("layer-0 weights == manual softmax(QK^T/sqrt(d) + key bias)", torch.allclose(aw[0], ref, atol=1e-5), f"max diff {float((aw[0] - ref).abs().max()):.2e}")

# gradients with large radii
m1.train(); xg = torch.randn(20, T, 8, requires_grad=True); out = enc1(xg, key_bias=AA.key_bias(torch.full((20, T - 20), 1e4), 0.5)); out.sum().backward()
check("finite output/grad at radius 1e4", torch.isfinite(out).all() and all(torch.isfinite(p.grad).all() for p in enc1.parameters() if p.grad is not None))

# real minibatch with the trained stars_fc_s0 weights
store = load_store(); sp = split_indices(store)
S.ACI = S.setup_aci(store, sp, "dist", 1.0); print("q_ref (dist) =", round(S.ACI["q_ref"], 3), "m; cold-start share train", round(S.ACI["cold_start_share_train"], 3))
mt = S.build_model(dev); mt.load_state_dict(torch.load(OUT / "stars_fc_s0/best.pt", map_location="cpu")); mt.eval()
idx = sp["dev"][:16]; d = S.make_batch(store, idx, dev, cache={})
for t in S.ET: check(f"edge_kbias shape {t[1]}", d[t].edge_kbias.shape == (d[t].edge_attr.shape[0], T) and (d[t].edge_kbias[:, :20] == 0).all() and (d[t].edge_kbias[:, 20:] < 0).all())
with torch.no_grad():
    mu0, _ = mt.encoder(d)
    mg = AA.make_gated(S.build_model(dev)); mg.load_state_dict(mt.state_dict()); mg.eval(); mu1, _ = mg.encoder(d)
    S.ACI = None; d0 = S.make_batch(store, idx, dev, cache={}); mu2, _ = mg.encoder(d0)
check("gated model, no bias attached == trained baseline", torch.allclose(mu0["bystander"], mu2["bystander"], atol=1e-5))
print("latent shift from the bias on untrained-for-it weights (mean |d mu|):", float((mu0["bystander"] - mu1["bystander"]).abs().mean()))
# attention mass on forecast keys, real edges, layer 0, with vs without bias
S.ACI = S.setup_aci(store, sp, "dist", 1.0); d = S.make_batch(store, idx, dev, cache={}); enc = mg.encoder.edge_encoders["snsb"]
with torch.no_grad():
    ea = d[S.ET[2]].edge_attr; kb = d[S.ET[2]].edge_kbias
    _, a0 = enc(ea, return_attn=True); _, a1 = enc(ea, key_bias=kb, return_attn=True)
for nm, a in (("no bias", a0), ("ACI bias q0 = q_ref", a1)):
    f = a[0][..., 20:].sum(-1).mean().item(); print(f"  p->p edges, layer 0: forecast mass {f:.3f} (12 of 32 keys), per forecast key {f / 12:.4f}, per observed key {(1 - f) / 20:.4f}  [{nm}]")
# obs_only (node features + pooling from observed rows): forecast enters ONLY through attention
S.ACI = None; d = S.make_batch(store, idx, dev, cache={}); mo = AA.make_gated(S.build_model(dev), obs_only=True); mo.load_state_dict(mt.state_dict()); mo.eval()
def lat_with(d_, fc_shift, kb_val):
    d2 = d_.clone()
    for t in S.ET:
        ea = d2[t].edge_attr.clone(); ea[:, 20:] += fc_shift; d2[t].edge_attr = ea
        kb = torch.zeros(ea.shape[0], T); kb[:, 20:] = kb_val; d2[t].edge_kbias = kb
    with torch.no_grad(): return mo.encoder(d2)[0]["bystander"]
a0, a1 = lat_with(d, 0.0, -1e9), lat_with(d, 3.0, -1e9)
check("obs_only + forecast keys masked: latents unchanged when forecast rows change", torch.equal(a0, a1), f"max diff {float((a0 - a1).abs().max()):.2e}")
b0, b1 = lat_with(d, 0.0, 0.0), lat_with(d, 3.0, 0.0)
check("obs_only, forecast attended: latents DO change with the forecast (attention path open)", float((b0 - b1).abs().max()) > 1e-3, f"max diff {float((b0 - b1).abs().max()):.2e}")
c0, c1 = lat_with(d, 0.0, -2.0), lat_with(d, 3.0, -2.0)
check("obs_only: stronger penalty -> smaller forecast influence", float((c0 - c1).abs().mean()) < float((b0 - b1).abs().mean()), f"mean |d| bias 0: {float((b0 - b1).abs().mean()):.3f}, bias -2: {float((c0 - c1).abs().mean()):.3f}")
m_plain = AA.make_gated(S.build_model(dev)); m_plain.load_state_dict(mt.state_dict()); m_plain.eval(); mo_ = mo; mo = m_plain
p0, p1 = lat_with(d, 0.0, -1e9), lat_with(d, 3.0, -1e9); mo = mo_
check("without obs_only the leak exists: masked keys still let the forecast change latents", float((p0 - p1).abs().max()) > 1e-3, f"max diff {float((p0 - p1).abs().max()):.2e}")
print(f"{sum(ok)}/{len(ok)} checks passed")
