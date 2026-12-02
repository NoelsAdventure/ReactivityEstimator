"""Aggregate humanlabel/arms_<direction>.npz: per arm, mean (and range) over the 3 encoder seeds per framework, and ensembles (3 seeds of one framework; all 6 runs) with clip-bootstrap CIs.
Also writes a null for the human-trained arms by repeating h_only with 30 label permutations (seed-0 runs). Output humanlabel/report.json"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(_SELF.parents[1]))
import hum_eval as H, hum_arms as A
from common import OUT
KEY = {"robot": "F1_3", "person": "AUROC"}; rep = {}
for dr in ("robot", "person"):
    z = np.load(OUT / "humanlabel" / f"arms_{dr}{A.SUF}.npz"); yh = H.Y_H[dr]; names = sorted({k.split("|")[1] for k in z.files}); rep[dr] = {"support": np.bincount(yh).tolist(), "arms": {}}
    for a in names:
        row = {}
        for fw, runs in A.RUNS.items():
            P = [z[f"{r}|{a}"] for r in runs]; sc = [H.score(dr, yh, p) for p in P]; k = KEY[dr]
            ens = np.mean(P, 0); row[fw] = {"mean": float(np.mean([s[k] for s in sc])), "min": float(min(s[k] for s in sc)), "max": float(max(s[k] for s in sc)), "ens3": H.score(dr, yh, ens)[k]}
        allp = np.mean([z[f"{r}|{a}"] for fw in A.RUNS for r in A.RUNS[fw]], 0); s6 = H.score(dr, yh, allp); row["ens6"] = {**s6, "ci": H.boot_ci(dr, yh, allp, KEY[dr])}
        if dr == "person": row["ens6"]["ci_avoid_F1"] = H.boot_ci(dr, yh, allp, "avoid_F1")
        rep[dr]["arms"][a] = row
    # null for human-trained arms: h_only with permuted human labels (seed-0 STARS and hybrid runs)
    null = []; rng = np.random.default_rng(1)
    s, sp, Y, _ = H.store(); k_ = A.K[dr]; folds = H.outer_folds()
    for rep_i in range(30):
        perm = rng.permutation(len(yh)); ys = yh[perm]; outs = []
        for fw in A.RUNS:
            run_ = A.RUNS[fw][0]; lat = np.load(OUT / run_ / "latents.npz"); hl = np.load(OUT / run_ / "human_latents.npy"); mu, sd = lat["train"].mean(0), lat["train"].std(0) + 1e-6; Xh = (hl - mu) / sd
            hs = A.onehot(ys, k_) if dr == "person" else A.onehot(ys, 5); out = np.zeros((len(yh), k_), np.float32)
            for tr, dv, te in folds: out[te] = A.probs(A.train_head(dr, Xh[tr], hs[tr], Xh[dv], ys[dv], seed=0)[0], Xh[te])
            outs.append(out)
        null.append(H.score(dr, yh, np.mean(outs, 0))[KEY[dr]])
    rep[dr]["null_h_only_permuted"] = {"mean": float(np.nanmean(null)), "p95": float(np.nanpercentile(null, 95)), "n": len(null)}
json.dump(rep, open(OUT / "humanlabel" / f"report{A.SUF}.json", "w"), indent=1)
for dr in rep:
    print(dr, "support", rep[dr]["support"], "null(h_only permuted)", {k: round(v, 3) for k, v in rep[dr]["null_h_only_permuted"].items()})
    for a, r in rep[dr]["arms"].items():
        print(f"  {a:20s} stars {r['stars']['mean']:.3f} ({r['stars']['min']:.3f}-{r['stars']['max']:.3f}) hybrid {r['hybrid']['mean']:.3f} ({r['hybrid']['min']:.3f}-{r['hybrid']['max']:.3f})  ens3 s/h {r['stars']['ens3']:.3f}/{r['hybrid']['ens3']:.3f}  ens6 {r['ens6'][KEY[dr]]:.3f} {[round(x,2) for x in r['ens6']['ci']]}")

# ---- paired clip-bootstrap of every arm's 6-run ensemble against the P3_lin ensemble (same recipe), plus the exact earlier recipe as a reference (common.fit_probe, no standardisation)
from common import fit_probe, probe_predict
ref = {}
for dr in ("robot", "person"):
    z = np.load(OUT / "humanlabel" / f"arms_{dr}{A.SUF}.npz"); yh = H.Y_H[dr]; key = KEY[dr]; names = sorted({k.split("|")[1] for k in z.files})
    ens = {a: np.mean([z[f"{r}|{a}"] for fw in A.RUNS for r in A.RUNS[fw]], 0) for a in names}; base = ens["P3_lin"]; pb = {}
    for a in names:
        v = []
        for ix in H._B:
            sa, sb = H.score(dr, yh[ix], ens[a][ix])[key], H.score(dr, yh[ix], base[ix])[key]
            if np.isfinite(sa) and np.isfinite(sb): v.append(sa - sb)
        pb[a] = {"mean": float(np.mean(v)), "ci": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
    rep[dr]["paired_vs_P3_lin_ens6"] = pb
    if dr == "robot":  # exact earlier recipe, 3 head seeds, mean per-seed F1_3, per run
        s, sp, Y, r = H.store(); out = {}
        for fw, runs in A.RUNS.items():
            vals = []
            for run_ in runs:
                lat = np.load(OUT / run_ / "latents.npz"); hl = np.load(OUT / run_ / "human_latents.npy")
                vals.append(float(np.mean([H.score("robot", yh, np.eye(5)[probe_predict(fit_probe(lat["train"], Y["robot"]["train"], lat["dev"], Y["robot"]["dev"], seed=h, device="cpu")[0], hl, device="cpu")])["F1_3"] for h in range(3)])))
            out[fw] = {"per_run": vals, "mean": float(np.mean(vals))}
        ref["robot_P3_reference_recipe"] = out
rep["reference"] = ref
json.dump(rep, open(OUT / "humanlabel" / f"report{A.SUF}.json", "w"), indent=1)
print("reference recipe (common.fit_probe):", json.dumps(ref))
for dr in ("robot", "person"):
    print(dr, "paired vs P3_lin ens6:", {a: (round(v["mean"], 3), [round(x, 2) for x in v["ci"]]) for a, v in rep[dr]["paired_vs_P3_lin_ens6"].items() if a != "P3_lin"})
