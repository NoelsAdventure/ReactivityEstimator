"""Robot->human control for 2B: same matched people, same labels, same probe recipe and label subsets, but encoders/inputs = released trajectories (2A encoders).
(a) controlled-test matched people (probe trained on the lidar-cohort train people, evaluated on the lidar-cohort test people);
(b) human q_robot_action test: people present in both the lidar human set and the released-trajectory SNS set, scored with each model on its own windows.
Writes stage2b/rh_control.json."""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(_SELF.parents[1]))
import common
from common import OUT, WS, fit_probe, label_subsets, metrics, probe_predict
B = WS / "datasets/scand_stars_aligned"; A = B / "v1_stage2/stage2a"
def load(path):
    z = np.load(path); return {k: z[k] for k in z.files}
full = load(B / "v1_stage2/stage2_v1.npz"); lid = load(B / "v1_stage2b/stage2_v1.npz")
epf = pd.read_parquet(B / "v1_stage2/episodes.parquet"); epl = pd.read_parquet(B / "v1_stage2b/episodes.parquet")
sp_f = {s: np.where(epf.controlled_split.values == s)[0] for s in ("train", "dev", "test")}; sp_l = {s: np.where(epl.controlled_split.values == s)[0] for s in ("train", "dev", "test")}
row_of = {e: i for i, e in enumerate(full["episode"])}
def nodes(store, idx):
    r, p = np.where(store["person_valid"][idx]); return idx[r], p
# latent row in the full store's per-split latents for (episode, person_id)
fidx = {}
for s in sp_f:
    r, p = nodes(full, sp_f[s])
    for j, (a, b) in enumerate(zip(r, p)): fidx[(s, full["episode"][a], int(full["person_id"][a, b]))] = j
sel = {}
for s in sp_l:
    r, p = nodes(lid, sp_l[s]); sel[s] = np.array([fidx[(s, lid["episode"][a], int(lid["person_id"][a, b]))] for a, b in zip(r, p)])
    assert (lid["label"][r, p] == full["label"][[row_of[lid["episode"][a]] for a in r], [np.where(full["person_id"][row_of[lid["episode"][a]]] == lid["person_id"][a, b])[0][0] for a, b in zip(r, p)]]).all()
y = {s: lid["label"][nodes(lid, sp_l[s])].astype(int) for s in sp_l}
subs = json.loads((OUT / "label_subsets.json").read_text())
# human people intersection
mh = pd.read_csv(OUT / "sns_lidar/people_robot.csv"); m0 = pd.read_csv(A / "sns_test/people.csv"); m0["i0"] = np.arange(len(m0))
mm = mh.assign(il=np.arange(len(mh))).merge(m0[["clip", "person", "i0"]], on=["clip", "person"], how="inner"); yh = mm.label.values
print("human people: lidar set", len(mh), "| released-window set", len(m0), "| both", len(mm), "| support", np.bincount(yh, minlength=5).tolist())
H = {"stars_lidar": np.load(OUT / "sns_lidar/latents_stars.npy")[mm.il.values], "hybrid_lidar": np.load(OUT / "sns_lidar/latents_hybrid.npy")[mm.il.values],
     "stars_released": np.load(A / "sns_test/latents_stars.npy")[mm.i0.values], "hybrid_released": np.load(A / "sns_test/latents_hybrid.npy")[mm.i0.values]}
runs = {"stars_lidar": (OUT / "stars_lidar_m_s0/latents.npz", False), "hybrid_lidar": (OUT / "hybrid_lidar_m_s0/latents.npz", False),
        "stars_released": (A / "stars_release_m_s0/latents.npz", True), "hybrid_released": (A / "hybrid_release_m_s0/latents.npz", True)}
res = {}
for name, (lp, rel) in runs.items():
    L = np.load(lp); tr, dv, te = (L[s][sel[s]] if rel else L[s] for s in ("train", "dev", "test")); res[name] = {}
    for fr in ("0.01", "0.1", "1.0"):
        a, b = [], []
        for sd in range(3):
            ids = np.array(subs[f"{fr}_{sd}"]); lin, _ = fit_probe(tr[ids], y["train"][ids], dv, y["dev"], seed=sd)
            a.append(metrics(y["test"], probe_predict(lin, te))); b.append(metrics(yh, probe_predict(lin, H[name])))
        f = lambda ms, k: float(np.mean([m[k] for m in ms]))
        res[name][fr] = {"ctest": {k: f(a, k) for k in ("accuracy", "macro_F1_3", "macro_F1_5_fixed")}, "human": {k: f(b, k) for k in ("accuracy", "macro_F1_3", "macro_F1_5_fixed")}}
res["support"] = {"controlled_test": np.bincount(y["test"], minlength=5).tolist(), "human_intersection": np.bincount(yh, minlength=5).tolist(), "n_human": int(len(mm))}
res["always_not_consider_human"] = metrics(yh, np.full(len(yh), 4))
json.dump(res, open(OUT / "rh_control.json", "w"), indent=1)
print("controlled-test matched people (support %s)" % res["support"]["controlled_test"])
for n in runs: print("%-16s" % n, " | ".join("%s acc %.3f F1_3 %.3f F1_5 %.3f" % (fr[:4], *[res[n][fr]["ctest"][k] for k in ("accuracy", "macro_F1_3", "macro_F1_5_fixed")]) for fr in ("0.01", "0.1", "1.0")))
print("human q_robot_action, same %d people (support %s); always not_consider acc %.3f F1_3 %.3f" % (len(mm), res["support"]["human_intersection"], res["always_not_consider_human"]["accuracy"], res["always_not_consider_human"]["macro_F1_3"]))
for n in runs: print("%-16s" % n, " | ".join("%s acc %.3f F1_3 %.3f" % (fr[:4], *[res[n][fr]["human"][k] for k in ("accuracy", "macro_F1_3")]) for fr in ("0.01", "0.1", "1.0")))
