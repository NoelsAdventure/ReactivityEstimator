"""Human -> robot (q_person_action: avoid vs rest) under the human-label protocols P2a (5-fold CV grouped by recording, pooled) and P2b (one fixed sha256-ordered 60/20/20 recording split), frozen-latent probes, CPU.
Sources: SCAND-matched lidar (2B encoders stars/hybrid seeds 0-2, 117 people) and SNS-native (2A seed-0 encoders, 136 people); also scored on the 67 people present in both (P2a only). Features are standardised with the encoder's
STARS-train mean/std (as in hum_arms.py, so the lidar P2a reproduces CV_h_only). Variants: plain, class-weighted (inverse frequency in the training part), and for P2b a fixed-epoch probe (100 epochs, no dev selection; the dev part holds
one positive). Metrics: AUROC (headline), avoid F1 and balanced accuracy at the argmax, clip-bootstrap 95% intervals. Null: human labels permuted across people. Usage: python stage2/hum_p2r_p2ab.py"""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).parent))
WS = Path(__file__).resolve().parents[2]  # env must be set BEFORE common is imported (it reads S2_OUT / S2_STORE at import)
D2A = WS / "datasets/scand_stars_aligned/v1_stage2/stage2a"; D2B = WS / "datasets/scand_stars_aligned/v1_stage2b/stage2b"
os.environ["S2_OUT"] = str(D2B); os.environ["S2_STORE"] = str(WS / "datasets/scand_stars_aligned/v1_stage2b/stage2_v1.npz"); torch.set_num_threads(8)
from sns_native_eval import boot, fixed_split, folds
import hum_arms as HA
from hum_eval import auroc

SEEDS = (0, 1, 2)


def sc(y, p):
    pred = p.argmax(1); tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    return {"AUROC": auroc(y, p[:, 1]), "avoid_F1": 2 * tp / max(2 * tp + fp + fn, 1), "bal_acc": 0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1))}


def train_fixed(X, y, epochs=100, seed=0):
    g = torch.Generator().manual_seed(seed); net = torch.nn.Linear(X.shape[1], 2)
    with torch.no_grad(): net.weight.copy_(torch.randn(net.weight.shape, generator=g) * 0.01); net.bias.zero_()
    opt = torch.optim.Adam(net.parameters(), lr=1e-2); xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y)
    for _ in range(epochs): opt.zero_grad(); torch.nn.functional.cross_entropy(net(xt), yt).backward(); opt.step()
    return net.eval()


def fit_predict(variant, Xtr, ytr, Xdv, ydv, Xte, seed):
    if variant == "fixed": net = train_fixed(Xtr, ytr, seed=seed)
    else:
        w = None
        if variant == "cw": cnt = np.maximum(np.bincount(ytr, minlength=2), 1); w = (1.0 / cnt)[ytr]
        net, _ = HA.train_head("person", Xtr, HA.onehot(ytr, 2), Xdv, ydv, wtr=w, seed=seed)
    return HA.probs(net, Xte)


def protocol(Z, y, recs, variants=("plain", "cw"), do_p2b=True):
    out = {}
    for v in variants:
        pooled = {s: np.zeros((len(y), 2)) for s in SEEDS}
        for tr, dv, te in folds(recs):
            for s in SEEDS: pooled[s][te] = fit_predict(v, Z[tr], y[tr], Z[dv], y[dv], Z[te], s)
        out[("P2a", v)] = [pooled[s] for s in SEEDS]
    if do_p2b:
        from sns_native_eval import fixed_split as fs
        tr, dv, te = fs(recs)
        for v in list(variants) + ["fixed"]: out[("P2b", v)] = (te, [fit_predict(v, Z[tr], y[tr], Z[dv], y[dv], Z[te], s) for s in SEEDS])
    return out


def summarize(res, y, clips, overlap=None):
    o = {}
    for (pr, v), val in res.items():
        te, P = (np.arange(len(y)), val) if pr == "P2a" else val
        sets = {"all": te}
        if overlap is not None and pr == "P2a": sets["overlap"] = np.intersect1d(te, overlap)
        for nm, idx in sets.items():
            yy = y[idx]; pos = {int(i): j for j, i in enumerate(te)}; sel = np.array([pos[int(i)] for i in idx]); Ps = [p[sel] for p in P]
            per = [sc(yy, p) for p in Ps]; avg = np.mean(Ps, 0); cc = clips[idx]
            o[f"{pr}|{v}|{nm}"] = {"n": int(len(idx)), "n_pos": int(yy.sum()), **{k: float(np.mean([r[k] for r in per])) for k in per[0]}, "AUROC_ens_ci": boot(cc, lambda ix: auroc(yy[ix], avg[ix][:, 1]) if 0 < yy[ix].sum() < len(ix) else float("nan"))}
    return o


def null_auroc(Z, y, recs, n=30):
    rng = np.random.default_rng(1); v = []
    for _ in range(n):
        yp = y[rng.permutation(len(y))]; pooled = np.zeros((len(y), 2))
        for tr, dv, te in folds(recs): pooled[te] = fit_predict("plain", Z[tr], yp[tr], Z[dv], yp[dv], Z[te], 0)
        v.append(auroc(yp, pooled[:, 1]))
    return {"mean": float(np.nanmean(v)), "p95": float(np.nanpercentile(v, 95)), "n": n}


def main():
    nat = pd.read_csv(D2A / "sns_test/people.csv"); pl = pd.read_csv(WS / "datasets/scand_stars_aligned/v1_stage2/stage3_p2r/p2r_test.csv"); nat = nat.merge(pl[["clip", "person", "label"]].rename(columns={"label": "plabel"}), on=["clip", "person"], how="left", validate="1:1")
    assert nat.plabel.notna().all(); yn = (nat.plabel.values == 0).astype(int); lid = pd.read_csv(D2B / "sns_lidar/people.csv"); yl = (lid.label.values == 0).astype(int); assert (lid[["clip", "person"]].values == pd.read_csv(D2B / "sns_lidar/people_robot.csv")[["clip", "person"]].values).all()
    key = lambda d: list(zip(d["clip"], d.person)); both = set(key(nat)) & set(key(lid)); on = np.array([i for i, k in enumerate(key(nat)) if k in both]); ol = np.array([i for i, k in enumerate(key(lid)) if k in both])
    out = {"support_native": {"avoid": int(yn.sum()), "rest": int((1 - yn).sum())}, "support_lidar": {"avoid": int(yl.sum()), "rest": int((1 - yl).sum())}, "n_overlap": len(both), "lidar": {}, "native": {}, "null": {}}
    for fw in ("stars", "hybrid"):
        for s in SEEDS:
            run = f"{fw}_lidar_m_s{s}"; lat = np.load(D2B / run / "latents.npz"); mu, sd = lat["train"].mean(0), lat["train"].std(0) + 1e-6; Z = (np.load(D2B / run / "human_latents.npy") - mu) / sd
            out["lidar"][run] = summarize(protocol(Z, yl, lid.recording.values), yl, lid["clip"].values, ol)
            if s == 0: out["null"][f"lidar {fw} seed 0"] = null_auroc(Z, yl, lid.recording.values)
            print(run, "done", flush=True)
    for nm, run, f in (("STARS 2A seed 0", "stars_release_m_s0", "latents_stars.npy"), ("hybrid 2A seed 0, physical time", "hybrid_release_m_s0", "latents_hybrid.npy"), ("hybrid 2A seed 0, train-grid time", "hybrid_release_m_s0", "latents_hybrid_traingrid.npy")):
        lat = np.load(D2A / run / "latents.npz"); mu, sd = lat["train"].mean(0), lat["train"].std(0) + 1e-6; Z = (np.load(D2A / "sns_test" / f) - mu) / sd
        out["native"][nm] = summarize(protocol(Z, yn, nat.recording.values), yn, nat["clip"].values, on)
        if "physical" in nm or nm.startswith("STARS"): out["null"][f"native {nm}"] = null_auroc(Z, yn, nat.recording.values)
        print(nm, "done", flush=True)
    (D2B / "humanlabel/p2r_p2ab.json").write_text(json.dumps(out, indent=1)); (D2A / "sns_test/native_p2r.json").write_text(json.dumps(out["native"], indent=1)); print("wrote")


if __name__ == "__main__":
    main()
