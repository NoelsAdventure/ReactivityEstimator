"""Score the frozen encoders on the SNS human-labelled test windows. Probes are fitted exactly as in probe_run.py (train latents, dev picks the epoch, same nested
label subsets); only the evaluation set differs. Nothing here touches an encoder. Uncertainty: bootstrap over clips (1,000 resamples), paired for the difference."""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(_SELF.parents[1]))
from common import OUT, fit_probe, load_store, metrics, probe_predict, split_indices, target_nodes

store = load_store(); sp = split_indices(store); y = {s: target_nodes(store, sp[s])[2] for s in ("train", "dev")}
subs = json.loads((OUT / "label_subsets.json").read_text())
meta = pd.read_csv(OUT / "sns_test/people.csv"); yt = meta.label.values
z = np.load(OUT / "sns_test/sns_test_v1.npz"); probs = np.array([z["probs"][e, s] for e, s in zip(meta.episode, meta.slot)])
MODELS = {"stars": ("stars_release_m_s0", "latents_stars.npy"), "hybrid": ("hybrid_release_m_s0", "latents_hybrid.npy"), "hybrid_traingrid": ("hybrid_release_m_s0", "latents_hybrid_traingrid.npy")}
clips = meta["clip"].values; uclips = np.unique(clips); rng = np.random.default_rng(0); boots = [rng.choice(uclips, len(uclips)) for _ in range(1000)]
bidx = [np.concatenate([np.where(clips == c)[0] for c in b]) for b in boots]

def scores(pred):
    m = metrics(yt, pred); pa = float(probs[np.arange(len(pred)), pred].mean())
    return {"accuracy": m["accuracy"], "macro_F1_3": m["macro_F1_3"], "macro_F1_5_fixed": m["macro_F1_5_fixed"], "PA": pa}
def agg(preds):  # preds: seeds x people
    return {k: float(np.mean([scores(p)[k] for p in preds])) for k in ("accuracy", "macro_F1_3", "macro_F1_5_fixed", "PA")}
def boot(preds):
    out = {k: [] for k in ("accuracy", "macro_F1_3", "PA")}
    for ix in bidx:
        for k in out: out[k].append(np.mean([ {"accuracy": (p[ix] == yt[ix]).mean(), "macro_F1_3": metrics(yt[ix], p[ix])["macro_F1_3"], "PA": probs[ix][np.arange(len(ix)), p[ix]].mean()}[k] for p in preds]))
    return {k: np.array(v) for k, v in out.items()}
res, P = {}, {}
for name, (run, f) in MODELS.items():
    lat = np.load(OUT / run / "latents.npz"); te = np.load(OUT / "sns_test" / f)[:, :]; P[name] = {}
    for sub, ids in subs.items():
        ids = np.array(ids); lin, _ = fit_probe(lat["train"][ids], y["train"][ids], lat["dev"], y["dev"], seed=int(sub.split("_")[1]))
        P[name][sub] = probe_predict(lin, te)
    res[name] = {}
    for fr in ("0.01", "0.05", "0.1", "0.25", "0.5", "1.0"):
        preds = [P[name][f"{fr}_{s}"] for s in range(3)]; res[name][fr] = agg(preds)
maj = np.full(len(yt), 4); res["always_not_consider"] = scores(maj)
# paired bootstrap hybrid - stars at each budget
diff = {}
for fr in ("0.01", "0.1", "1.0"):
    a = boot([P["hybrid"][f"{fr}_{s}"] for s in range(3)]); b = boot([P["stars"][f"{fr}_{s}"] for s in range(3)])
    diff[fr] = {k: [float(np.mean(a[k] - b[k])), float(np.percentile(a[k] - b[k], 2.5)), float(np.percentile(a[k] - b[k], 97.5))] for k in a}
ci = {}
for name in ("stars", "hybrid"):
    for fr in ("0.1", "1.0"):
        b = boot([P[name][f"{fr}_{s}"] for s in range(3)]); ci[f"{name}_{fr}"] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in b.items()}
json.dump({"n_people": int(len(yt)), "n_clips": int(len(uclips)), "support": np.bincount(yt, minlength=5).tolist(), "results": res, "paired_hybrid_minus_stars": diff, "bootstrap_ci_95": ci,
           "per_class_100pct_seed0": {n: metrics(yt, P[n]["1.0_0"])["per_class"] for n in MODELS}}, open(OUT / "sns_test/sns_test_results.json", "w"), indent=1)
print("support", np.bincount(yt, minlength=5).tolist(), "| always not_consider:", {k: round(v, 3) for k, v in res["always_not_consider"].items()})
for name in MODELS:
    for fr in ("0.01", "0.1", "1.0"): print(f"{name:17s} {float(fr):>5.0%}", {k: round(v, 3) for k, v in res[name][fr].items()})
print("paired hybrid - stars (mean, 95% CI):", {fr: {k: [round(x, 3) for x in v] for k, v in d.items()} for fr, d in diff.items()})
