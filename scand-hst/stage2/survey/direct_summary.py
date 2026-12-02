"""Aggregate the no-latent runs (direct_clf.py): per configuration (cues, init, direction) the survey scores over the 3 seeds for cues real / masked out / shuffled, on gap-filled and on masked trajectories, with the 3-seed ensemble, a clip-bootstrap interval,
and the paired differences real - masked and real - shuffled (ensemble, clip bootstrap). Usage: python stage2/survey/direct_summary.py -> v1_stage2/stage2a/humanlabel/direct_summary.json"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(_SELF.parents[1]))
from common import OUT, metrics
from hum_eval import auroc

D = OUT / "sns_native_all"; meta = pd.read_csv(D / "people.csv"); yr = meta.label.values; yp = (meta.person_action_label.values == 0).astype(int); clips = meta["clip"].values
uc = np.unique(clips); rng = np.random.default_rng(0); BIDX = [np.concatenate([np.where(clips == c)[0] for c in rng.choice(uc, len(uc))]) for _ in range(300)]
def score(direction, P, ix=None):
    ix = np.arange(len(yp)) if ix is None else ix
    return auroc(yp[ix], P[ix][:, 1]) if direction == "person" else metrics(yr[ix], P[ix].argmax(1))["macro_F1_3"]
out = {}
for cues in ("none", "attn", "clf", "both"):
    for init in ("scratch", "pretrained"):
        for direction in ("person", "robot"):
            runs = [OUT / f"direct_{cues}_{init}_{direction}_s{s}" for s in (0, 1, 2)]; runs = [r for r in runs if (r / "run.json").exists()]
            if not runs: continue
            key = f"{cues}|{init}|{direction}"; row = {"seeds": len(runs), "epochs": [json.loads((r / "run.json").read_text())["epochs_run"] for r in runs], "tracks": {}}
            for track in ("filled", "masked"):
                modes = ("real",) if cues == "none" else ("real", "mask", "shuffle"); P = {}; sc = {}
                for m in modes:
                    P[m] = [np.load(r / "survey_probs.npz")[f"{track}_{m}"] for r in runs]; sc[m] = [score(direction, p) for p in P[m]]
                ens = {m: sum(P[m]) / len(runs) for m in modes}; t = {}
                for m in modes:
                    d = [score(direction, ens[m], ix) for ix in BIDX]; d = [x for x in d if np.isfinite(x)]
                    t[m] = {"per_seed": [float(x) for x in sc[m]], "mean": float(np.mean(sc[m])), "ens": float(score(direction, ens[m])), "ens_ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
                for ref in ("mask", "shuffle"):
                    if ref in modes:
                        dd = [score(direction, ens["real"], ix) - score(direction, ens[ref], ix) for ix in BIDX]; dd = [x for x in dd if np.isfinite(x)]
                        t[f"real_minus_{ref}"] = [float(score(direction, ens["real"]) - score(direction, ens[ref])), float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))]
                row["tracks"][track] = t
            out[key] = row; print(key, {tr: round(row["tracks"][tr]["real"]["mean"], 3) for tr in row["tracks"]}, flush=True)
(OUT / "humanlabel" / "direct_summary.json").write_text(json.dumps(out, indent=1)); print("done", len(out))
