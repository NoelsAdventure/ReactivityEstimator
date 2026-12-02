"""Final comparison for robot->human on the 117 human-labelled lidar people: probability ensembles of the fine-tuned encoders (B2) against the frozen-probe baseline (P3_lin ensemble of the 6 baseline runs),
paired clip bootstrap. Also the fine-tuned P1 test scores. Writes humanlabel/final.json."""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(_SELF.parents[1]))
import hum_eval as H
from common import OUT
yh = H.Y_H["robot"]; z = np.load(OUT / "humanlabel" / "arms_robot.npz"); zs = np.load(OUT / "humanlabel" / "arms_robot_sw.npz")
ft = {fw: [np.load(OUT / f"{fw}_lidar_ft_s{s}" / "ft_human_probs.npy") for s in range(3)] for fw in ("stars", "hybrid")}
ftr = {fw: [json.load(open(OUT / f"{fw}_lidar_ft_s{s}" / "ft_result.json")) for s in range(3)] for fw in ft}
base6 = np.mean([z[f"{fw}_lidar_m_s{s}|P3_lin"] for fw in ("stars", "hybrid") for s in range(3)], 0)
cands = {"baseline_P3_lin_ens6": base6, "ft_stars_ens3": np.mean(ft["stars"], 0), "ft_hybrid_ens3": np.mean(ft["hybrid"], 0), "ft_ens6": np.mean(ft["stars"] + ft["hybrid"], 0),
         "mlp_probe_ens6": np.mean([z[f"{fw}_lidar_m_s{s}|P3_mlp"] for fw in ("stars", "hybrid") for s in range(3)], 0),
         "ft_ens6_plus_mlp_ens6": 0.5 * np.mean(ft["stars"] + ft["hybrid"], 0) + 0.5 * np.mean([z[f"{fw}_lidar_m_s{s}|P3_mlp"] for fw in ("stars", "hybrid") for s in range(3)], 0),
         "ft_ens6_plus_CV_mixed_ens6": 0.5 * np.mean(ft["stars"] + ft["hybrid"], 0) + 0.5 * np.mean([z[f"{fw}_lidar_m_s{s}|CV_mixed"] for fw in ("stars", "hybrid") for s in range(3)], 0)}
out = {"support": np.bincount(yh, minlength=5).tolist(), "arms": {}, "ft_per_run": {fw: [{"P1_F1_3": r["P1_F1_3"], "P3_F1_3": r["P3_F1_3"], "epochs": r["epochs_run"]} for r in ftr[fw]] for fw in ft}}
for n, p in cands.items():
    sc = H.score("robot", yh, p); ci = H.boot_ci("robot", yh, p, "F1_3")
    d = [H.score("robot", yh[ix], p[ix])["F1_3"] - H.score("robot", yh[ix], base6[ix])["F1_3"] for ix in H._B]
    out["arms"][n] = {"F1_3": sc["F1_3"], "acc": sc["acc"], "ci": ci, "paired_vs_baseline": [float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    print(f"{n:28s} F1_3 {sc['F1_3']:.3f} [{ci[0]:.2f},{ci[1]:.2f}] acc {sc['acc']:.3f}  paired vs baseline {np.mean(d):+.3f} [{np.percentile(d,2.5):+.2f},{np.percentile(d,97.5):+.2f}]")
json.dump(out, open(OUT / "humanlabel" / "final.json", "w"), indent=1)
