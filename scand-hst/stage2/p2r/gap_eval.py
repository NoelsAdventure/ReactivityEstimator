"""Option-3 evaluation (hybrid only): the 157 linked SNS people with lidar tracks that may have gaps (masked). Frozen-probe baseline (STARS-label linear probe, same recipe as the ablation) and the fine-tuned hybrids
(abl_finetune_hybrid.py --extra sns_lidar_gap), scored on all 157, on the 117 fully covered people, and on the 40 with gaps, with clip-bootstrap intervals for the ensemble."""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(_SELF.parents[1]))
from common import OUT, fit_probe, load_store, metrics, probe_predict, split_indices, target_nodes
import hum_eval as H
GD = os.environ.get("GAP_DIR", "sns_lidar_gap"); m = pd.read_csv(OUT / GD / "people_robot.csv"); y = m.label.values; full = m.full.values == 1; clips = m["clip"].values
s = load_store(); sp = split_indices(s); Y = {k: target_nodes(s, sp[k])[2] for k in ("train", "dev")}
uc = np.unique(clips); rng = np.random.default_rng(0); B = [np.concatenate([np.where(clips == c)[0] for c in rng.choice(uc, len(uc))]) for _ in range(1000)]
f3 = lambda yy, p: metrics(yy, p)["macro_F1_3"]
probs = {"probe": [], "ft": []}; per = {"probe": [], "ft": []}
for sd in range(3):
    run = f"hybrid_lidar_m_s{sd}"; lat = np.load(OUT / run / "latents.npz"); hl = np.load(OUT / run / f"human_latents_{GD}.npy"); P = np.zeros((len(y), 5)); preds = []
    for h in range(3):
        lin, _ = fit_probe(lat["train"], Y["train"], lat["dev"], Y["dev"], seed=h); pr = probe_predict(lin, hl); preds.append(pr); P += np.eye(5)[pr] / 3
    probs["probe"].append(P); grp = (m.link.values == "box") if "link" in m else np.zeros(len(y), bool)
    per["probe"].append({"box_linked": float(np.mean([f3(y[grp], p[grp]) for p in preds])) if grp.any() else None, "all": float(np.mean([f3(y, p) for p in preds])), "full": float(np.mean([f3(y[full], p[full]) for p in preds])), "gap": float(np.mean([f3(y[~full], p[~full]) for p in preds]))})
    q = np.load(OUT / f"hybrid_lidar_ft_s{sd}" / f"ft_probs_{GD}.npy"); probs["ft"].append(q); pr = q.argmax(1)
    per["ft"].append({"box_linked": f3(y[grp], pr[grp]) if grp.any() else None, "all": f3(y, pr), "full": f3(y[full], pr[full]), "gap": f3(y[~full], pr[~full])})
out = {"people": int(len(y)), "full": int(full.sum()), "gap": int((~full).sum()), "support_all": np.bincount(y, minlength=5).tolist(), "support_gap": np.bincount(y[~full], minlength=5).tolist(), "per_run": per}
for k in probs:
    e = np.mean(probs[k], 0); pr = e.argmax(1); ci = [float(np.percentile([f3(y[ix], pr[ix]) for ix in B], q_)) for q_ in (2.5, 97.5)]
    out[f"{k}_ens3"] = {"box_linked": f3(y[grp], pr[grp]) if grp.any() else None, "all": f3(y, pr), "all_ci": ci, "full": f3(y[full], pr[full]), "gap": f3(y[~full], pr[~full])}
d = [f3(y[ix], np.mean(probs["ft"], 0).argmax(1)[ix]) - f3(y[ix], np.mean(probs["probe"], 0).argmax(1)[ix]) for ix in B]; out["ft_minus_probe_ens3"] = [float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
(OUT / "humanlabel" / f"gap_eval_{GD}.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "per_run"}, indent=1)); print("per run probe", [{a: (round(b, 3) if b is not None else None) for a, b in r.items()} for r in per["probe"]]); print("per run ft", [{a: (round(b, 3) if b is not None else None) for a, b in r.items()} for r in per["ft"]])
