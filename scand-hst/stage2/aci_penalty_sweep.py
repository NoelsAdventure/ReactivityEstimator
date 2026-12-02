"""Does turning the forecast down move the forecast model toward plain STARS? Inference-only penalty sweep on the leak-closed, NO-penalty model.
Model: aci_none_obs_s<seed> (STARS on the T=32 observed+forecast store, node features + pooling from observed rows only, trained without penalty).
At latent extraction only (the encoder cannot adapt), every forecast key gets the same additive bias b (attention weight multiplied by e^b):
b = 0 (x1), log 0.5, log 0.25, log 0.1, log 0.01, and fully masked (forecast cut out: latents then depend on observed rows only).
Plus the per-person ACI bias b_k = -log(1 + q_k/(f*q0_k)) with f = 1, 0.25, 0.05 (q_k per-person normalised-ACI radius, q0_k offline 90% radius of step k).
Scored with the figure protocol (3,672 MT-matched people, rule-v2 person->robot, LR C=0.3 balanced, 5-fold recording-grouped CV).
Output reports/aci_penalty_sweep.json. Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; SEEDS=0,1,2 python stage2/aci_penalty_sweep.py"""
import os, sys, json
from pathlib import Path
B = (Path(__file__).resolve().parents[2] / "datasets/scand_stars_aligned")
os.environ.update(S2_STORE=str(B / "v1_stage2_fc/stage2_v1.npz"), S2_OUT=str(B / "v1_stage2_fc/stage2a"), S2_T="32")
import numpy as np, pandas as pd, torch
sys.path.insert(0, "src"); sys.path.insert(0, "stage2")
import stars_run as S, aci_attn as AA, common as C
from sklearn.metrics import f1_score
from scand_hst.mt import classify_table as ct
from scand_hst.mt.build_windows_vit import OUT_DEFAULT

st = C.load_store(); sp = C.split_indices(st); dev = torch.device("cuda:0")
z = np.load(OUT_DEFAULT / "behaviour_windows.npz"); meta = pd.read_parquet(OUT_DEFAULT / "behaviour_meta.parquet"); Bl = np.load(OUT_DEFAULT / "ft_eval" / "behaviour_latents.npz")
er, sl = [], []
for k in ("train", "dev"):
    r, p, _ = C.target_nodes(st, sp[k]); er += list(r); sl += list(p)
key = {(st["episode"][r], int(st["person_id"][r, p])): i for i, (r, p) in enumerate(zip(er, sl))}
mi = np.array([key.get((e, int(p)), -1) for e, p in zip(meta.episode, meta.person)]); ok = mi >= 0; y = (Bl["yp"][ok] == 0).astype(int); g = z["rec"][ok]
ACIN = S.setup_aci(st, sp, "norm_h", 1.0)   # per-person radii + q0_k
SET = [("x1 (no penalty)", ("const", 0.0)), ("x0.5", ("const", np.log(0.5))), ("x0.25", ("const", np.log(0.25))), ("x0.1", ("const", np.log(0.1))),
       ("x0.01", ("const", np.log(0.01))), ("forecast cut out", ("const", -1e9)),
       ("ACI per-person, q0_k x1", ("aci", 1.0)), ("ACI per-person, q0_k x0.25", ("aci", 0.25)), ("ACI per-person, q0_k x0.05", ("aci", 0.05))]


def batch_with_bias(idx, mode):
    S.ACI = None; d = S.make_batch(st, idx, dev, cache={})
    kind, v = mode
    for t in S.ET:
        E = d[t].edge_attr.shape[0]; kb = torch.zeros(E, 32, device=dev)
        if kind == "const": kb[:, 20:] = v
        d[t].edge_kbias = kb
    if kind == "aci":   # rebuild per-edge biases with the same person->edge mapping as training
        S.ACI = dict(ACIN, q0=ACIN["q0"] * v); d2 = S.make_batch(st, idx, dev, cache={})
        for t in S.ET: d[t].edge_kbias = d2[t].edge_kbias.to(dev)
        S.ACI = None
    return d


@torch.no_grad()
def latents(model, idx, mode, bs=64):
    out = []
    for k in range(0, len(idx), bs):
        sub = idx[k:k + bs]; d = batch_with_bias(sub, mode); mu, _ = model.encoder(d); ofs = 0
        for b_, i in enumerate(sub):
            n = int(st["person_valid"][i].sum()); out.append(torch.cat([mu["robot"][b_].expand(n, -1), mu["bystander"][ofs:ofs + n]], 1).cpu().numpy()); ofs += n
    return np.concatenate(out)


if __name__ == "__main__":
    res = {}
    for seed in [int(s) for s in os.environ.get("SEEDS", "0").split(",")]:
        m = AA.make_gated(S.build_model(dev), obs_only=True); m.load_state_dict(torch.load(C.OUT / f"aci_none_obs_s{seed}/best.pt", map_location=dev)); m.eval()
        for name, mode in SET:
            X = np.vstack([latents(m, sp[s], mode) for s in ("train", "dev")])[mi[ok]]; pr, _ = ct.cv(X, y, g, True); f = float(f1_score(y, pr))
            res.setdefault(name, {})[seed] = f; print(f"seed {seed} {name:30s} F1 {f:.3f}", flush=True)
    X0 = np.vstack([np.load(C.OUT.parent.parent / "v1_stage2/stage2a/stars_release_m_s0/latents.npz")[s] for s in ("train", "dev")])[mi[ok]]
    res["reference: STARS T=20 (seed 0)"] = {0: float(f1_score(y, ct.cv(X0, y, g, True)[0]))}
    json.dump(res, open("reports/aci_penalty_sweep.json", "w"), indent=1)
    for n, v in res.items(): print(f"{n:32s} mean F1 {np.mean(list(v.values())):.3f}  per seed {[round(x, 3) for x in v.values()]}")
