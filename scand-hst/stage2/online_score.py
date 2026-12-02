"""Step 2 of 2 (PyTorch env): fit the STARS-label probe on the training latents of the run and score the prefix latents from online_eval.py on all 399 survey people (F1_3, accuracy, clip bootstrap).
Usage: S2_STORE=.. S2_OUT=.. python stage2/online_score.py [run_tag]"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from common import OUT, fit_probe, load_store, metrics, probe_predict, split_indices, target_nodes
run = sys.argv[1] if len(sys.argv) > 1 else "hybrid_release_m_s0"; D = OUT / "sns_native_all"; meta = pd.read_csv(D / "people.csv"); y = meta.label.values; z = np.load(D / f"online_latents_{run}.npz")
store = load_store(); sp = split_indices(store); lat = np.load(OUT / run / "latents.npz"); Y = {k: target_nodes(store, sp[k])[2] for k in ("train", "dev")}
probes = [fit_probe(lat["train"], Y["train"], lat["dev"], Y["dev"], seed=h)[0] for h in range(3)]
clips = meta["clip"].values; uc = np.unique(clips); rng = np.random.default_rng(0); B = [np.concatenate([np.where(clips == c)[0] for c in rng.choice(uc, len(uc))]) for _ in range(500)]; res = {}
for k in (1, 2, 3, 4, 6, 8, 10):
    X, seen = z[f"X{k}"], z[f"seen{k}"]; pred = np.mean([np.eye(5)[probe_predict(p, X)] for p in probes], 0).argmax(1); m = seen; idx = np.where(m)[0]
    f3 = metrics(y[m], pred[m])["macro_F1_3"]; base = metrics(y[m], np.full(m.sum(), 4))["macro_F1_3"]
    ci = [float(np.percentile([metrics(y[np.intersect1d(ix, idx)], pred[np.intersect1d(ix, idx)])["macro_F1_3"] for ix in B], q)) for q in (2.5, 97.5)]
    res[k] = {"n_scored": int(m.sum()), "F1_3": float(f3), "ci": ci, "acc": float(metrics(y[m], pred[m])["accuracy"]), "always_not_consider_F1_3": float(base), "support": np.bincount(y[m], minlength=5).tolist(), "predicted": np.bincount(pred[m], minlength=5).tolist()}
    print(f"first {k:2d} steps: scored {m.sum():3d}/399  F1_3 {f3:.3f} {[round(c, 2) for c in ci]}  acc {res[k]['acc']:.3f}  always-not_consider {base:.3f}  predicted {res[k]['predicted']}", flush=True)
(D / f"online_eval_{run}.json").write_text(json.dumps(res, indent=1))
