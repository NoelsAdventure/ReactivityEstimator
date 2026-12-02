"""Nearest-neighbour LiDAR store (v1_stage2b) against the Kalman store (v1_stage2k): same STARS windows, same 117 human-labelled people, same protocols. Reads abl_rh.json (robot -> human P1/P3/P2a/P2b F1_3), person_basic.json (human -> robot AUROC)
and the fine-tune results of both stores. Writes reports/kf_store_compare.json and prints the tables."""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import json
from pathlib import Path
import numpy as np
B = _SELF.parents[3] / "datasets/scand_stars_aligned"; ST = {"nearest-neighbour tracks": B / "v1_stage2b/stage2b", "Kalman tracks": B / "v1_stage2k/stage2k"}; out = {}
for sn, d in ST.items():
    out[sn] = {}
    for fw in ("stars", "hybrid"):
        rows = [json.load(open(d / f"{fw}_lidar_m_s{s}" / "abl_rh.json")) for s in range(3)]; out[sn][fw] = {k: {"mean": float(np.mean([r[k]["F1_3"] for r in rows])), "per_seed": [r[k]["F1_3"] for r in rows]} for k in ("P1", "P3", "P2a", "P2b")}
    pb = json.load(open(d / "humanlabel" / "person_basic.json")) if (d / "humanlabel" / "person_basic.json").exists() else None; out[sn]["person_probe"] = pb
    for tag, nm in (("hybrid_lidar_ft", "hybrid_ft_robot"), ("hybrid_lidar_ft_person", "hybrid_ft_person"), ("stars_lidar_ft", "stars_ft_robot")):
        try: rs = [json.load(open(d / f"{tag}_s{s}" / "ft_result.json")) for s in range(3)]
        except Exception: continue
        k1, k3 = ("P1_AUROC", "P3_AUROC") if "person" in nm else ("P1_F1_3", "P3_F1_3"); out[sn][nm] = {"P1_per_seed": [r[k1] for r in rs], "P3_per_seed": [r[k3] for r in rs], "P1_mean": float(np.mean([r[k1] for r in rs])), "P3_mean": float(np.mean([r[k3] for r in rs]))}
(_SELF.parents[2] / "reports" / "kf_store_compare.json").write_text(json.dumps(out, indent=1))
f = lambda v: " / ".join(f"{x:.3f}" for x in v)
for sn, o in out.items():
    print(f"== {sn}")
    for fw in ("stars", "hybrid"): print(f"  frozen {fw:7s} robot->human F1_3: " + "  ".join(f"{k} {o[fw][k]['mean']:.3f} ({f(o[fw][k]['per_seed'])})" for k in ("P1", "P3", "P2a", "P2b")))
    if o.get("person_probe"): print("  frozen human->robot AUROC:", {k: (round(v["auroc_mean"], 3), round(v["ens3"], 3)) for k, v in o["person_probe"].items()})
    for nm in ("hybrid_ft_robot", "stars_ft_robot", "hybrid_ft_person"):
        if nm in o: print(f"  fine-tuned {nm}: P1 {o[nm]['P1_mean']:.3f} ({f(o[nm]['P1_per_seed'])}) | human {o[nm]['P3_mean']:.3f} ({f(o[nm]['P3_per_seed'])})")
