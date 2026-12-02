"""Human -> robot AUROC for the STARS and hybrid baselines only, in whichever store S2_OUT/S2_STORE point to (used to compare the nearest-neighbour and Kalman LiDAR stores). Output humanlabel/person_basic.json."""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(_SELF.parents[1]))
import hum_eval as H
import hum_person_cues as C
from common import OUT
res = {}
for nm, tag in (("STARS", "stars_lidar_m"), ("hybrid", "hybrid_lidar_m")):
    pl = C.fit_probs([f"{tag}_s{i}" for i in range(3)]); sc = [H.score("person", C.yh, p) for p in pl]; ens = np.mean(pl, 0); e = H.score("person", C.yh, ens)
    res[nm] = {"auroc_per_seed": [s["AUROC"] for s in sc], "auroc_mean": float(np.mean([s["AUROC"] for s in sc])), "ens3": e["AUROC"], "ens3_ci": H.boot_ci("person", C.yh, ens, "AUROC")}; print(nm, {k: (np.round(v, 3).tolist() if not isinstance(v, float) else round(v, 3)) for k, v in res[nm].items()})
(OUT / "humanlabel").mkdir(exist_ok=True); (OUT / "humanlabel" / "person_basic.json").write_text(json.dumps(res, indent=1))
