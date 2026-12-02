"""All 399 human-labelled survey people (the survey's own trajectories, 15 recordings, 60 clips). Input variants: `masked` (missing steps stay missing; hybrid only) and `filled` (gaps interpolated, ends held, as STARS's own pipeline completes tracks;
needed for STARS). Models: 2A encoders (pretrained on the released trajectories), 3 seeds. Protocols: P3 (probe trained on STARS labels, scored on the survey) and P2a (survey labels, 5-fold CV grouped by recording, inner split picks the epoch).
Directions: robot -> human (F1_3, q_robot_action) and human -> robot (AUROC for avoid, q_person_action; probe trained on rule-v2 labels for P3). Clip bootstrap. Usage: S2_STORE=.. S2_OUT=.. python stage2/all399_eval.py
Needs, per run: <run>/human_latents_<variant dir>.npy from abl_embed.py with SNS_DIR=sns_native_all (masked) or sns_native_all_filled."""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from common import OUT, fit_probe, load_store, metrics, probe_predict, split_indices, target_nodes
from p2r_data import rule_v2
import hum_eval as H

D = OUT / os.environ.get("SNS_DIR", "sns_native_all"); meta = pd.read_csv(D / "people.csv")
KEEP = np.arange(len(meta))   # SUBSET_FROM=<people.csv> restricts the scored people to those (clip, person) pairs (the embeddings keep the full table order)
if os.environ.get("SUBSET_FROM"):
    sub = pd.read_csv(os.environ["SUBSET_FROM"]); ks = set(zip(sub["clip"], sub.person.astype(int))); KEEP = np.array([i for i, (c_, p_) in enumerate(zip(meta["clip"], meta.person.astype(int))) if (c_, p_) in ks])
meta = meta.iloc[KEEP].reset_index(drop=True); yr = meta.label.values; yp = (meta.person_action_label.values == 0).astype(int); clips = meta["clip"].values; recs = meta.recording.values
store = load_store(); sp = split_indices(store); rule = rule_v2(store["robot"][:, None, :10, :2], store["pos"][:, :, :10, :2]) & store["person_valid"]
Y = {"robot": {k: target_nodes(store, sp[k])[2] for k in ("train", "dev")}, "person": {}}
for k in ("train", "dev"): r_, p_, _ = target_nodes(store, sp[k]); Y["person"][k] = rule[r_, p_].astype(int)
uc = np.unique(clips); rng = np.random.default_rng(0); BIDX = [np.concatenate([np.where(clips == c)[0] for c in rng.choice(uc, len(uc))]) for _ in range(500)]
ur = np.array(sorted(np.unique(recs))); FOLDS = []
for i in range(5):
    te = ur[i::5]; rest = np.array([r for r in ur if r not in te]); dv = rest[::4]; mte, mdv = np.isin(recs, te), np.isin(recs, dv); FOLDS.append((np.where(~mte & ~mdv)[0], np.where(mdv)[0], np.where(mte)[0]))


def onehot(y, k): return np.eye(k)[y]


def head_probs(lin_pred_fn, X): return lin_pred_fn(X)


def p3(run, hl, direction):
    lat = np.load(OUT / run / "latents.npz"); k = 5 if direction == "robot" else 2; P = np.zeros((len(hl), k))
    for h in range(3):
        lin, _ = fit_probe_k(lat["train"], Y[direction]["train"], lat["dev"], Y[direction]["dev"], h, k); P += pred_k(lin, hl) / 3
    return P


def fit_probe_k(xt, yt, xd, yd, seed, k):
    import torch
    g = torch.Generator().manual_seed(seed); lin = torch.nn.Linear(xt.shape[1], k)
    with torch.no_grad(): lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) * 0.01); lin.bias.zero_()
    lin = lin.to("cuda"); X = torch.tensor(xt, dtype=torch.float32, device="cuda"); Yt = torch.tensor(yt, device="cuda"); Xd = torch.tensor(xd, dtype=torch.float32, device="cuda"); opt = torch.optim.Adam(lin.parameters(), lr=1e-2); best, st = -1, None
    for ep in range(400):
        opt.zero_grad(); torch.nn.functional.cross_entropy(lin(X), Yt).backward(); opt.step()
        if ep % 10 == 9:
            with torch.no_grad(): pr = lin(Xd).argmax(1).cpu().numpy()
            m = metrics(yd, pr)["macro_F1_3"] if k == 5 else float(np.mean([(pr[yd == c] == c).mean() for c in (0, 1) if (yd == c).any()]))
            if m > best: best, st = m, {a: b.clone() for a, b in lin.state_dict().items()}
    lin.load_state_dict(st); return lin, best


def pred_k(lin, X):
    import torch
    with torch.no_grad(): return torch.softmax(lin(torch.tensor(X, dtype=torch.float32, device="cuda")), 1).cpu().numpy()


def cv(hl, y, k):
    out = np.zeros((len(y), k))
    for tr, dv, te in FOLDS:
        for h in range(3):
            lin, _ = fit_probe_k(hl[tr], y[tr], hl[dv], y[dv], h, k); out[te] += pred_k(lin, hl[te]) / 3
    return out


def score(direction, P):
    y = yr if direction == "robot" else yp
    if direction == "robot": s = metrics(y, P.argmax(1)); return {"F1_3": s["macro_F1_3"], "acc": s["accuracy"]}
    return {"AUROC": H.auroc(y, P[:, 1])}


def boot(direction, P):
    y = yr if direction == "robot" else yp; key = "F1_3" if direction == "robot" else "AUROC"; v = []
    for ix in BIDX:
        x = (metrics(y[ix], P[ix].argmax(1))["macro_F1_3"] if direction == "robot" else H.auroc(y[ix], P[ix][:, 1])); v.append(x)
    v = [a for a in v if np.isfinite(a)]; return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def run_family(name, tag, variant, seeds):
    res = {}
    for direction in ("robot", "person"):
        k = 5 if direction == "robot" else 2; y = yr if direction == "robot" else yp; key = "F1_3" if direction == "robot" else "AUROC"; per = {"P3": [], "P2a": []}; ens = {"P3": 0, "P2a": 0}
        for s in seeds:
            run = f"{tag}_s{s}"; hl = np.load(OUT / run / f"human_latents_{variant}.npy")[KEEP]; a = p3(run, hl, direction); b = cv(hl, y, k)
            for nm, P in (("P3", a), ("P2a", b)): per[nm].append(score(direction, P)[key]); ens[nm] = ens[nm] + P / len(seeds)
        res[direction] = {nm: {"per_seed": per[nm], "mean": float(np.mean(per[nm])), "ens": score(direction, ens[nm])[key], "ens_ci": boot(direction, ens[nm])} for nm in per}
        print(f"{name:34s} {direction:6s}", {nm: (round(res[direction][nm]["mean"], 3), [round(x, 3) for x in per[nm]], round(res[direction][nm]["ens"], 3)) for nm in per}, flush=True)
    return res


if __name__ == "__main__":
    fams = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}; out = {}
    for name, (tag, variant, seeds) in fams.items(): out[name] = run_family(name, tag, variant, seeds)
    (OUT / "humanlabel" / os.environ.get("ALL399_OUT", "all399.json")).write_text(json.dumps(out, indent=1))
    print("always not_consider F1_3 (robot):", round(metrics(yr, np.full(len(yr), 4))["macro_F1_3"], 3), "| support robot", np.bincount(yr, minlength=5).tolist(), "| person avoid", int(yp.sum()), "of", len(yp))
