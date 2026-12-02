"""Stage 2A `stars_release_m`: retrain STARS (repo `UnifiedGNNVAE`, SNSB path) on released motion only, then save frozen latents.

Model = stars/src/models/unified_gnn_vae_v1.py unchanged, with the settings of the released checkpoint trial (hidden 256, latent 128,
2 message-passing layers, dropout 0) and the SNSB edge encoder swapped for a 5-layer one (the class hard-codes 3). Loss = repo
`compute_loss` for SNSB: edge MSE per edge type weighted 3.0 / 3.0 / 0.5 (normalised), no robot term, + beta * KL averaged over all nodes,
beta ramps 0 -> 0.1 over 50 epochs. Training uses every train episode uniformly (no label-statistics sampler, no labels at all).
Early stopping on the dev reconstruction+KL loss (patience 20, only after the ramp). Test is never read here.

Usage: python stage2/stars_run.py --seed 0 --gpu 0 [--epochs 300]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "stars/src"))
from common import short_store, OUT, T, STORE, edge_targets, load_store, split_indices  # noqa: E402
from models import unified_gnn_vae_v1 as U  # noqa: E402
import aci_attn  # noqa: E402

ET = U.EDGE_TYPES
W = {ET[0]: 3.0, ET[1]: 3.0, ET[2]: 0.5}  # SNSB weights from train_unified_gnn_vae_v3.EDGE_LOSS_WEIGHTS


def episode_edges(store, i):
    pv = store["person_valid"][i]
    n = int(pv.sum())
    e, _, _ = edge_targets(store["robot"][i:i + 1], store["pos"][i:i + 1][:, :n], pv[None, :n])
    return e[0], n


_cache = {}
ACI = None   # ACI-weighted forecast attention (aci_attn.py): {"q": radii [E,21,12] m, "q0": m, ...}; None = original encoder path
USE_MASK = False   # encoder input: unobserved rows (store pos_valid False, or hidden by the training augmentation) are zeroed, so STARS can score tracks with missing steps
AUG_P, AUG_RNG = 0.0, None


def aug_mask(n, T_=20):
    """Training augmentation: with probability AUG_P a person keeps only a random window of rows [s, e] (s in 0..8, e in 12..19) with 20% of the rows dropped inside it (at least 5 rows kept)."""
    m = np.ones((n, T_), bool)
    for j in range(n):
        if AUG_RNG.random() < AUG_P:
            s_, e_ = int(AUG_RNG.integers(0, 9)), int(AUG_RNG.integers(12, T_)); keep = np.zeros(T_, bool); keep[s_:e_ + 1] = True; keep &= AUG_RNG.random(T_) > 0.2
            if keep.sum() < 5: keep[:5] = True
            m[j] = keep
    return m


def _chan(v):
    """v [E,T] row validity -> [E,T,8]: channels 0-3 need the row, the step-difference channels 4-7 need the row and the previous one."""
    vd = v.copy(); vd[:, 1:] = v[:, 1:] & v[:, :-1]
    return np.stack([v] * 4 + [vd] * 4, -1)


def make_batch(store, idx, device, cache=None, aug=False):
    cache = _cache if cache is None else cache
    d = HeteroData()
    ea = {t: [] for t in ET}
    ei = {t: [] for t in ET}
    evt = {t: [] for t in ET}; evin = {t: [] for t in ET}; ekb = {t: [] for t in ET}
    off, nb = 0, []
    for b, i in enumerate(idx):
        if i not in cache:
            cache[i] = episode_edges(store, i)
        e, n = cache[i]
        nb.append(n)
        pvr = store["pos_valid"][i][:n].astype(bool); am = (pvr & aug_mask(n)) if (aug and AUG_P > 0) else pvr
        pp = [(a, c) for a in range(1, n + 1) for c in range(1, n + 1) if a != c]
        rb = [(0, c) for c in range(1, n + 1)]
        br = [(a, 0) for a in range(1, n + 1)]
        for t, pairs, mk in ((ET[0], rb, lambda a, c: (b, off + c - 1)), (ET[1], br, lambda a, c: (off + a - 1, b)), (ET[2], pp, lambda a, c: (off + a - 1, off + c - 1))):
            if pairs:
                rowf = (lambda v, a, c: v[c - 1]) if t == ET[0] else ((lambda v, a, c: v[a - 1]) if t == ET[1] else (lambda v, a, c: v[a - 1] & v[c - 1]))
                evt[t].append(torch.tensor(_chan(np.stack([rowf(pvr, a, c) for a, c in pairs]))).float()); evin[t].append(torch.tensor(_chan(np.stack([rowf(am, a, c) for a, c in pairs]))).float())
                if ACI is not None:
                    qe = np.full((len(pairs), T - aci_attn.T_OBS), ACI["q_ref"], np.float32) if ACI["const"] else aci_attn.edge_radii(ACI["q"][i, :n], pairs, ET.index(t))
                    ekb[t].append(aci_attn.key_bias(torch.from_numpy(qe), ACI["q0"]))
                ea[t].append(torch.tensor(np.stack([e[a, c] for a, c in pairs])))
                ei[t].append(torch.tensor([mk(a, c) for a, c in pairs]).T)
        off += n
    d["robot"].num_nodes = len(idx)
    d["bystander"].num_nodes = off
    for t in ET:
        d[t].edge_index = torch.cat(ei[t], 1) if ei[t] else torch.zeros(2, 0, dtype=torch.long)
        d[t].edge_attr = torch.cat(ea[t]) if ea[t] else torch.zeros(0, T, 8)
        d[t].edge_vt = torch.cat(evt[t]) if evt[t] else torch.zeros(0, T, 8); d[t].edge_vin = torch.cat(evin[t]) if evin[t] else torch.zeros(0, T, 8)
        if ACI is not None and ekb[t]: d[t].edge_kbias = torch.cat(ekb[t])
    d.dataset_id = torch.tensor([U.SNSB_ID])
    d.n_people = torch.tensor(nb)
    return d.to(device)


NO_DIFF = False  # ablation: zero the step-difference channels (4-7) at the ENCODER input only; the reconstruction target keeps them


def enc_input(d):
    if not NO_DIFF and not USE_MASK:
        return d
    d2 = d.clone()
    for t in ET:
        d2[t].edge_attr = d2[t].edge_attr.clone()
        if USE_MASK: d2[t].edge_attr = d2[t].edge_attr * d2[t].edge_vin
        if NO_DIFF: d2[t].edge_attr[..., 4:] = 0
    return d2


def loss_fn(edge_recons, d, mu, lv, beta):
    ls, ws = [], []
    for t in ET:
        if t in edge_recons:
            ls.append((((edge_recons[t] - d[t].edge_attr) ** 2) * d[t].edge_vt).sum() / d[t].edge_vt.sum().clamp(min=1.0))   # mean over the observed entries (all entries when every row is observed)
            ws.append(W[t])
    w = torch.tensor(ws, device=ls[0].device)
    rec = (w * torch.stack(ls)).sum() / w.sum()
    allmu = torch.cat([mu[k] for k in U.NODE_TYPES if mu[k].shape[0]])
    alllv = torch.cat([lv[k] for k in U.NODE_TYPES if lv[k].shape[0]])
    kl = -0.5 * torch.mean(1 + alllv - allmu.pow(2) - alllv.exp())
    return rec + beta * kl, rec, kl


def build_model(device, latent=128):
    m = U.UnifiedGNNVAE(hidden_dim=256, latent_dim=latent, num_mp_layers=2, dropout=0.0, snsb_timesteps=T)
    m.encoder.edge_encoders["snsb"] = U.TemporalEdgeEncoder(256, T, n_heads=4, n_layers=5, ff_dim=512, dropout=0.0)
    return m.to(device)


@torch.no_grad()
def run_eval(model, store, idx, device, beta, bs=64):
    model.eval()
    s = np.zeros(3)
    n = 0
    for k in range(0, len(idx), bs):
        d = make_batch(store, idx[k:k + bs], device)
        _, recons, mu, lv = model(enc_input(d))
        tot, rec, kl = loss_fn(recons, d, mu, lv, beta)
        s += np.array([tot.item(), rec.item(), kl.item()]) * len(idx[k:k + bs])
        n += len(idx[k:k + bs])
    return (s / n).tolist()


@torch.no_grad()
def latents(model, store, idx, device, bs=64):
    """Posterior means: [robot | person] for each real person, in (episode, slot) order. Eval mode, no sampling."""
    model.eval()
    out = []
    for k in range(0, len(idx), bs):
        sub = idx[k:k + bs]
        d = make_batch(store, sub, device)
        mu, _ = model.encoder(enc_input(d))
        ofs = 0
        for b, i in enumerate(sub):
            n = int(store["person_valid"][i].sum())
            out.append(torch.cat([mu["robot"][b].expand(n, -1), mu["bystander"][ofs:ofs + n]], 1).cpu().numpy())
            ofs += n
    return np.concatenate(out)


def setup_aci(store, sp, kind, factor):
    if kind.endswith("_h"):   # one q0 per forecast step: the offline 90% split-conformal radius of the HST error at that step (camera+HMR2 stream, TRAIN recordings)
        A_ = setup_aci(store, sp, kind[:-2], 1.0); sm = json.load(open(Path(__file__).resolve().parents[1] / "reports/camhmr_aci_summary.json"))
        q0h = np.array([r[0] for r in sm["initial_radius_m"]["pooled"]], np.float64) * factor
        assert len(q0h) == T - aci_attn.T_OBS and (q0h > 0).all()
        A_.update({"q0": q0h, "q0_per_horizon_m": q0h.round(3).tolist(), "factor": factor, "kind": kind, "q0_source": "reports/camhmr_aci_summary.json initial_radius_m.pooled (90% split-conformal, train recordings)"})
        return A_
    """Radii from aci_radii.npz (camhmr_aci_radii.py). q_ref = median over every forecast token of every edge of the TRAIN episodes, with the same
    person->edge mapping as the gate (each edge token counted once); computed from train only."""
    if T != 32: raise SystemExit("--aci needs the T=32 forecast store (S2_STORE=.../v1_stage2_fc/stage2_v1.npz S2_T=32)")
    if kind == "norm":   # per-person radius: normalised ACI (camhmr_aci_norm.py)
        R = np.load(STORE.parent / "aci_radii_norm.npz"); q = R["q_norm"].astype(np.float32); cold = R["cold_norm"]; rf = "aci_radii_norm.npz"
    else:
        R = np.load(STORE.parent / "aci_radii.npz"); q = R["q_pooled" if kind == "pooled" else "q_dist"].astype(np.float32); cold = R["cold_pooled" if kind == "pooled" else "cold_dist"]; rf = "aci_radii.npz"
        assert (R["t_end_ns"] > 0).all()
    assert q.shape[:2] == store["person_valid"].shape and np.isfinite(q[store["person_valid"].astype(bool)]).all()
    vals = []
    for i in sp["train"]:
        n = int(store["person_valid"][i].sum()); qp = q[i, :n]
        vals += [qp.ravel(), qp.ravel(), (qp[:, None] + qp[None]).reshape(-1, qp.shape[1])[~np.eye(n, dtype=bool).ravel()].ravel()]
    vals = np.concatenate(vals); q_ref = float(np.median(vals[np.isfinite(vals)]))
    if not q_ref > 0: raise SystemExit(f"q_ref {q_ref} not positive")
    return {"q": q, "q_ref": q_ref, "q0": q_ref * factor, "factor": factor, "kind": kind, "const": kind == "const",
            "radii_file": str(STORE.parent / rf), "cold_start_share_train": float(cold[sp["train"]][store["person_valid"][sp["train"]]].mean()),
            "mapping": "r->p, p->r: person radius; p->p: q_i + q_j; observed rows: no bias"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=4.37e-4)
    ap.add_argument("--tag", default="stars_release_m")
    ap.add_argument("--latent", type=int, default=128); ap.add_argument("--beta-max", type=float, default=0.1); ap.add_argument("--no-diff", action="store_true"); ap.add_argument("--short-window", type=float, default=0.0)
    ap.add_argument("--mask-aug", type=float, default=0.0, help="STARS that can score partial tracks: zero the unobserved rows at the encoder input and hide the rows of this fraction of people (random windows) during training")
    ap.add_argument("--aci", default="none", choices=["none", "dist", "pooled", "const", "norm", "norm_h", "dist_h"], help="ACI-weighted forecast attention (needs the T=32 forecast store): radii from v1_stage2_fc/aci_radii.npz q_dist / q_pooled; const = one fixed radius q_ref for every forecast token")
    ap.add_argument("--q0-factor", type=float, default=1.0, help="q0 = q_ref * factor, q_ref = median token radius on train episodes (same edge mapping); for *_h kinds q0_h = factor * offline 90%% radius of step h")
    ap.add_argument("--obs-only", action="store_true", help="close the forecast paths that bypass temporal attention: node starting features and edge pooling from observed rows only (aci_attn.make_gated obs_only)")
    a = ap.parse_args()
    global NO_DIFF, USE_MASK, AUG_P, AUG_RNG, ACI
    NO_DIFF = a.no_diff; USE_MASK = a.mask_aug > 0; AUG_P = a.mask_aug; AUG_RNG = np.random.default_rng(a.seed + 1)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device("cpu" if a.gpu < 0 else f"cuda:{a.gpu}")
    store = load_store()
    sp = split_indices(store)
    run = OUT / f"{a.tag}_s{a.seed}"
    run.mkdir(parents=True, exist_ok=True)
    model = build_model(dev, a.latent)
    aci_info = {"aci": a.aci, "obs_only": a.obs_only}
    if a.obs_only: model = aci_attn.make_gated(model, obs_only=True)
    if a.aci != "none":
        ACI = setup_aci(store, sp, a.aci, a.q0_factor)
        if not a.obs_only: model = aci_attn.make_gated(model)
        aci_info.update({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in ACI.items() if k != "q"})
        print("ACI attention:", aci_info, flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    log, best, bad = [], 1e9, 0
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        beta = min(a.beta_max, a.beta_max * ep / 50)
        model.train()
        perm = rng.permutation(sp["train"])
        tr = np.zeros(3)
        st_ep, cache_ep = (short_store(store, perm, rng, a.short_window), {}) if a.short_window > 0 else (store, None)  # arm B1: SNS-style short windows for a fraction of training episodes
        for k in range(0, len(perm), a.bs):
            d = make_batch(st_ep, perm[k:k + a.bs], dev, cache_ep, aug=True)
            _, recons, mu, lv = model(enc_input(d))
            tot, rec, kl = loss_fn(recons, d, mu, lv, beta)
            opt.zero_grad()
            tot.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr += np.array([tot.item(), rec.item(), kl.item()]) * len(perm[k:k + a.bs])
        tr /= len(perm)
        dv = run_eval(model, store, sp["dev"], dev, beta)
        log.append({"epoch": ep, "beta": beta, "train": tr.tolist(), "dev": dv})
        print(f"ep {ep:3d} beta {beta:.3f} train {tr[0]:.4f} (rec {tr[1]:.4f} kl {tr[2]:.3f}) dev {dv[0]:.4f} (rec {dv[1]:.4f} kl {dv[2]:.3f}) {time.time() - t0:.0f}s", flush=True)
        if ep > 50:
            if dv[0] < best - 1e-4:
                best, bad = dv[0], 0
                torch.save(model.state_dict(), run / "best.pt")
            else:
                bad += 1
                if bad >= 20:
                    break
    if not (run / "best.pt").exists():
        torch.save(model.state_dict(), run / "best.pt")
    model.load_state_dict(torch.load(run / "best.pt"))
    lat = {s: latents(model, store, sp[s], dev) for s in ("train", "dev", "test")}
    np.savez_compressed(run / "latents.npz", **lat)
    (run / "run.json").write_text(json.dumps({"run_id": a.tag, "seed": a.seed, "motion_source": "released_stars", "modality": "motion_only", "params": n_params, "epochs_run": ep,
                                              "best_dev_loss": best, "log": log, "split": "controlled (recording-grouped)", "latent": a.latent, "beta_max": a.beta_max, "no_diff": a.no_diff, "short_window": a.short_window, "mask_aug": a.mask_aug, "aci_attention": aci_info}, indent=1))
    print("done", n_params, "params; latents", {k: v.shape for k, v in lat.items()})


if __name__ == "__main__":
    main()
