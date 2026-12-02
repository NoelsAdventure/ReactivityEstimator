"""Fine-tuned hybrids (label loss, STARS / rule-v2 labels only) with different per-step inputs, scored on the 117 human-labelled people: robot -> human F1_3 and human -> robot AUROC, 3 encoder seeds, ensemble of the 3 with a clip bootstrap
and the paired difference to the motion-only hybrid. Writes humanlabel/ft_compare.json."""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(_SELF.parents[1]))
import hum_eval as H
from common import OUT
MODELS = {"hybrid, motion only": ("hybrid_lidar_ft", "hybrid_lidar_ft"), "hybrid + skeleton input": ("hybrid_lidar_ft_ms", "hybrid_lidar_ft_ms"), "hybrid + head yaw input": ("hybrid_lidar_ft_mh", "hybrid_lidar_ft_mh"), "hybrid + skeleton + head yaw input": ("hybrid_lidar_ft_msh", "hybrid_lidar_ft_msh")}
res = {}
for dr in ("robot", "person"):
    yh = H.Y_H[dr]; key = "F1_3" if dr == "robot" else "AUROC"; P = {}; res[dr] = {}
    for nm, (r_, p_) in MODELS.items():
        d = r_ if dr == "robot" else p_ + "_person"; runs = [json.load(open(OUT / f"{d}_s{s}" / "ft_result.json")) for s in range(3)]; probs = [np.load(OUT / f"{d}_s{s}" / "ft_human_probs.npy") for s in range(3)]
        p1 = [r["P1_F1_3" if dr == "robot" else "P1_AUROC"] for r in runs]; p3 = [r["P3_F1_3" if dr == "robot" else "P3_AUROC"] for r in runs]; ens = np.mean(probs, 0); P[nm] = ens; e = H.score(dr, yh, ens)
        res[dr][nm] = {"P1_per_seed": p1, "P3_per_seed": p3, "P1_mean": float(np.mean(p1)), "P3_mean": float(np.mean(p3)), "ens3": e[key], "ens3_ci": H.boot_ci(dr, yh, ens, key)}
    base = P["hybrid, motion only"]
    for nm, p in P.items():
        dd = [H.score(dr, yh[ix], p[ix])[key] - H.score(dr, yh[ix], base[ix])[key] for ix in H._B]; dd = [x for x in dd if np.isfinite(x)]; res[dr][nm]["paired_vs_motion_only"] = [float(np.mean(dd)), float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))]
    print(dr, "support", np.bincount(yh).tolist())
    for nm, v in res[dr].items(): print(f"  {nm:36s} test(P1) {v['P1_mean']:.3f} {[round(x, 3) for x in v['P1_per_seed']]} | human(P3) mean {v['P3_mean']:.3f} {[round(x, 3) for x in v['P3_per_seed']]} | ens3 {v['ens3']:.3f} {[round(x, 2) for x in v['ens3_ci']]} | paired {v['paired_vs_motion_only'][0]:+.3f} [{v['paired_vs_motion_only'][1]:+.2f},{v['paired_vs_motion_only'][2]:+.2f}]")
(OUT / "humanlabel" / "ft_compare.json").write_text(json.dumps(res, indent=1))
