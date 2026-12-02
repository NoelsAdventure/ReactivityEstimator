"""Seeds 0-2 summary for the ACI-attention variants with q0 per step (norm_h, dist_h) vs the matched no-penalty runs (aci_none); SUF=_obs (default) = leak-closed --obs-only runs.
Dev: aci_attn_eval.py --dev (probe epoch on held-out train recordings). Heuristic person->robot F1: the protocol of f1_distance_heuristic_variants.py
(3,672 MT-matched people, rule-v2, LR C=0.3 balanced, 5-fold recording-grouped CV). Output reports/aci_seed_summary.json.
Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; python stage2/aci/aci_seed_summary.py"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import os, sys, json, subprocess
from pathlib import Path
B = Path("/home/nail/Noel/social-nav/datasets/scand_stars_aligned"); O = B / "v1_stage2_fc/stage2a"
import numpy as np, pandas as pd
sys.path.insert(0, "src"); sys.path.insert(0, "stage2")
SUF = os.environ.get("SUF", "_obs")   # _obs = leak-closed runs (--obs-only); "" = original runs
VAR = {"no penalty": f"aci_none{SUF}", "weighted, q0 per step, per-person radius": f"aci_norm_h_f1{SUF}"}
env = dict(os.environ, S2_STORE=str(B / "v1_stage2_fc/stage2_v1.npz"), S2_OUT=str(O), S2_T="32")
runs = [f"{v}_s{s}" for v in VAR.values() for s in (0, 1, 2)]
subprocess.run([sys.executable, "stage2/aci_attn_eval.py", "--dev", *runs], env=env, check=True, stdout=subprocess.DEVNULL)
from common import OUT, load_store, split_indices, target_nodes
from sklearn.metrics import f1_score
from scand_hst.mt import classify_table as ct
from scand_hst.mt.build_windows_vit import OUT_DEFAULT
z = np.load(OUT_DEFAULT / "behaviour_windows.npz"); meta = pd.read_parquet(OUT_DEFAULT / "behaviour_meta.parquet"); Bl = np.load(OUT_DEFAULT / "ft_eval" / "behaviour_latents.npz")
st = load_store(); sp = split_indices(st); er, sl = [], []
for k in ("train", "dev"):
    r, p, _ = target_nodes(st, sp[k]); er += list(r); sl += list(p)
key = {(st["episode"][r], int(st["person_id"][r, p])): i for i, (r, p) in enumerate(zip(er, sl))}
mi = np.array([key.get((e, int(p)), -1) for e, p in zip(meta.episode, meta.person)]); ok = mi >= 0; y = (Bl["yp"][ok] == 0).astype(int); g = z["rec"][ok]
out = {}
for name, v in VAR.items():
    rows = []
    for s in (0, 1, 2):
        r = f"{v}_s{s}"; dv = json.load(open(O / r / "aci_eval_dev.json"))
        X = np.vstack([np.load(O / r / "latents.npz")[k] for k in ("train", "dev")])[mi[ok]]; pr, _ = ct.cv(X, y, g, True)
        rows.append({"seed": s, "dev_p2r_macroF1": dv["person->robot"]["macro_F1"], "dev_r2p_F1_3": dv["robot->person"]["F1_3"], "heuristic_p2r_F1": float(f1_score(y, pr))})
    df = pd.DataFrame(rows); out[name] = {"per_seed": rows, "mean": df.mean().to_dict(), "std": df.std(ddof=1).to_dict()}
    print(f"{name:42s}", " | ".join(f"{c} {df[c].mean():.3f} ± {df[c].std(ddof=1):.3f}" for c in ("dev_p2r_macroF1", "dev_r2p_F1_3", "heuristic_p2r_F1")), "| per seed heur", df.heuristic_p2r_F1.round(3).tolist())
X0 = np.vstack([np.load(OUT.parent.parent / "v1_stage2/stage2a/stars_release_m_s0/latents.npz")[k] for k in ("train", "dev")])[mi[ok]]; pr, _ = ct.cv(X0, y, g, True)
out["reference: STARS, no forecast (seed 0)"] = {"heuristic_p2r_F1": float(f1_score(y, pr))}; print("reference STARS no forecast (seed 0) heuristic p2r F1", round(float(f1_score(y, pr)), 3))
json.dump(out, open(f"reports/aci_seed_summary{SUF}.json", "w"), indent=1)
