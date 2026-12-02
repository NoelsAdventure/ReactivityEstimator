"""Orientation proxy check for pose_compare.py: (1) constant-guess baselines for the person's heading in the ROBOT frame (always facing away from the robot / toward it / random); (2) errors of every model split by walking direction relative to the robot (away < 45 deg, toward > 135 deg, crossing in between).
A model that only outputs 'facing away' would look good on the all-moving-people proxy, so only the crossing split (and the flip rates) say something about orientation. Usage: python -m scand_hst.pose_compare2"""
import json
import numpy as np
from . import pose_compare as PC
from .pose_compare import wrap


import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): PC.main()
A = PC.ARR; mv, rel, mov = A["mv"], A["rel"], A["moving"]; phi = wrap(mv - rel)   # walking direction in the robot frame at that time (0 = away from the robot, pi = toward it)
cat = {"away": np.abs(phi) < np.radians(45), "toward": np.abs(phi) > np.radians(135)}; cat["crossing"] = ~(cat["away"] | cat["toward"]); out = {"n_moving": int(mov.sum()), "split_counts": {k: int((v & mov).sum()) for k, v in cat.items()}, "baselines": {}, "models": {}}
rng = np.random.default_rng(0)
for name, rob in (("always_facing_away", np.zeros_like(phi)), ("always_facing_toward", np.full_like(phi, np.pi)), ("random_yaw", rng.uniform(-np.pi, np.pi, len(phi)))):
    clip = wrap(rob + rel); e = np.abs(wrap(clip - mv)); out["baselines"][name] = dict(all=float(np.degrees(np.median(e[mov]))), **{k: float(np.degrees(np.median(e[mov & v]))) if (mov & v).any() else None for k, v in cat.items()})
for m in A["body"]:
    for nm, y in (("body", A["body"][m]), ("head", A["head"][m])):
        e = np.abs(wrap(A["psi2clip"](y) - mv)); ok = mov & np.isfinite(e); out["models"][f"{m}_{nm}"] = dict(all=float(np.degrees(np.median(e[ok]))), **{k: (float(np.degrees(np.median(e[ok & v]))), float((e[ok & v] > np.pi / 2).mean())) if (ok & v).any() else None for k, v in cat.items()})
for nm, y in (("hmr2_smpl_global_orient_body", A["ysb"]), ("hmr2_smpl_head_rot_head", A["ysh"])):
    e = np.abs(wrap(A["psi2clip"](y) - mv)); ok = mov & np.isfinite(e); out["models"][nm] = dict(all=float(np.degrees(np.median(e[ok]))), **{k: (float(np.degrees(np.median(e[ok & v]))), float((e[ok & v] > np.pi / 2).mean())) for k, v in cat.items()})
PC.OUT.joinpath("orientation_baselines.json").write_text(json.dumps(out, indent=1))
print("moving frames", out["n_moving"], out["split_counts"]); print("baselines (median deg):", json.dumps(out["baselines"]))
print("| model signal | all | away: deg (flip>90) | toward | crossing |"); 
for k, v in out["models"].items(): print(f"| {k} | {v['all']:.0f} | " + " | ".join(f"{v[c][0]:.0f} ({v[c][1]:.0%})" if v[c] else "-" for c in ("away", "toward", "crossing")) + " |")
