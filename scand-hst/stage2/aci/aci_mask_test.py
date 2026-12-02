"""Sanity test (inference only, no retraining): does setting the attention to forecast keys to 0 turn the STARS+forecast encoder into plain STARS?
Model = aci_none_s0 (STARS on the T=32 observed+forecast store, trained without any penalty). Latents re-extracted for the train+dev people under:
  normal       : unchanged encoder
  mask_keys    : additive -1e9 on the 12 forecast KEYS in every temporal-attention layer (attention weight to forecast steps = 0)
  mask_pool    : mask_keys + the edge embedding is the mean over the 20 OBSERVED steps only (forecast tokens excluded from pooling)
  zero_input   : forecast rows of the encoder input set to 0 (edge features), no masking
Scored with the same protocol as f1_distance_heuristic_variants.py (3,672 MT-matched people, heuristic rule-v2 person->robot avoid, LR C=0.3
balanced, 5-fold recording-grouped CV). Output: reports/aci_mask_test.json.
Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; python stage2/aci/aci_mask_test.py"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import os, sys, json
from pathlib import Path
B = Path("/home/nail/Noel/social-nav/datasets/scand_stars_aligned")
os.environ.update(S2_STORE=str(B / "v1_stage2_fc/stage2_v1.npz"), S2_OUT=str(B / "v1_stage2_fc/stage2a"), S2_T="32")
import numpy as np, pandas as pd, torch
sys.path.insert(0, "src"); sys.path.insert(0, "stage2")
import stars_run as S, aci_attn as AA, common as C
from sklearn.metrics import f1_score
from scand_hst.mt import classify_table as ct
from scand_hst.mt.build_windows_vit import OUT_DEFAULT
from scand_hst.mt.classify_behaviour import robot_feats

st = C.load_store(); sp = C.split_indices(st); dev = torch.device("cuda:1")
model = AA.make_gated(S.build_model(dev)); model.load_state_dict(torch.load(C.OUT / "aci_none_s0/best.pt", map_location=dev)); model.eval()
enc = model.encoder.edge_encoders["snsb"]; orig_forward = enc.forward
MODE = {"m": "normal"}


def fwd(edge_attr, key_bias=None, return_attn=False):
    m = MODE["m"]
    if m == "normal": return orig_forward(edge_attr)
    if m == "zero_input":
        ea = edge_attr.clone(); ea[:, 20:] = 0; return orig_forward(ea)
    E, T = edge_attr.shape[:2]; kb = torch.zeros(E, T, device=edge_attr.device); kb[:, 20:] = -1e9
    x = enc.input_proj(edge_attr) + enc.pos_embed; nh = enc.transformer.layers[0].self_attn.num_heads
    mask = kb[:, None, None, :].expand(E, nh, T, T).reshape(E * nh, T, T)
    fp = torch.backends.mha.get_fastpath_enabled(); torch.backends.mha.set_fastpath_enabled(False)
    try:
        for layer in enc.transformer.layers: x = layer(x, src_mask=mask)
    finally: torch.backends.mha.set_fastpath_enabled(fp)
    if enc.transformer.norm is not None: x = enc.transformer.norm(x)
    return x[:, :20].mean(1) if m == "mask_pool" else x.mean(1)


enc.forward = fwd
z = np.load(OUT_DEFAULT / "behaviour_windows.npz"); meta = pd.read_parquet(OUT_DEFAULT / "behaviour_meta.parquet"); Bl = np.load(OUT_DEFAULT / "ft_eval" / "behaviour_latents.npz")
er, sl = [], []
for k in ("train", "dev"):
    r, p, _ = C.target_nodes(st, sp[k]); er += list(r); sl += list(p)
key = {(st["episode"][r], int(st["person_id"][r, p])): i for i, (r, p) in enumerate(zip(er, sl))}
mi = np.array([key.get((e, int(p)), -1) for e, p in zip(meta.episode, meta.person)]); ok = mi >= 0
y = (Bl["yp"][ok] == 0).astype(int); g = z["rec"][ok]; d = robot_feats(z["target"], z["rec"], z["t0_ns"])[:, 0][ok]
edges = np.array([0, 2, 3, 4, 5, 6, 8, 25]); b = np.digitize(d, edges) - 1
res = {}
ref = {"STARS (T=20, no forecast)": np.vstack([np.load(C.OUT.parent.parent / "v1_stage2/stage2a/stars_release_m_s0/latents.npz")[s] for s in ("train", "dev")])}
for m in ("normal", "mask_keys", "mask_pool", "zero_input"):
    MODE["m"] = m; lat = np.vstack([S.latents(model, st, sp[s], dev) for s in ("train", "dev")]); ref[f"aci_none_s0 {m}"] = lat
base = ref["aci_none_s0 normal"]
for n, x in ref.items():
    X = x[mi[ok]]; pr, _ = ct.cv(X, y, g, True); f = [f1_score(y[b == i], pr[b == i], zero_division=0) if y[b == i].sum() else None for i in range(4)]
    res[n] = {"F1": float(f1_score(y, pr)), "bins_0-2_2-3_3-4_4-5": f, "mean_abs_latent_change_vs_normal": float(np.abs(x - base).mean()) if x.shape == base.shape else None}
    print(f"{n:32s} F1 {res[n]['F1']:.3f}  bins {np.round([v for v in f], 2)}  |latent - normal| {res[n]['mean_abs_latent_change_vs_normal']}")
json.dump(res, open("reports/aci_mask_test.json", "w"), indent=1)
