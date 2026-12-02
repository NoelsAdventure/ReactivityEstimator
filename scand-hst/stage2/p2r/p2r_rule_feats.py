"""Per-person geometric features for the 399 SNS-annotated people (all observed steps, robot frame of step 0) + q_person_action votes, with a
recording-grouped dev/test split fixed here by sha256 of the recording id (dev = rule design, test = untouched until rules are frozen)."""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(_SELF.parents[1]))
from sns_verify_eval import SNS, clip_arrays
from p2r_data import P2R

CLS = {"avoiding": 0, "following": 1, "overtaking": 2, "yielding to": 3, "not considering": 4}

def feats(robot, p, goal):
    m = np.isfinite(p).all(1); t = np.where(m)[0]; r = robot[:, :2]
    f = {"obs": int(m.sum())}
    if len(t) < 2: return f
    q = p[t, :2]; rr = r[t]; d = np.linalg.norm(q - rr, axis=1)
    f.update(d0=d[0], d1=d[-1], dmin=d.min(), ddist=d[-1] - d[0], span=len(t))
    v = (q[-1] - q[0]) / (t[-1] - t[0]); f["pspeed"] = np.linalg.norm(v)
    rv = (r[-1] - r[0]) / 9; f["rspeed"] = np.linalg.norm(rv)
    f["disp"] = np.linalg.norm(q[-1] - q[0])
    # path straightness: displacement / path length
    L = np.linalg.norm(np.diff(q, axis=0), axis=1).sum(); f["straight"] = f["disp"] / L if L > 1e-6 else 1.0
    # lateral offset from robot->goal line, start and end, signed; and lateral velocity relative to that line
    g = goal / (np.linalg.norm(goal) + 1e-9); n = np.array([-g[1], g[0]])
    lat = q @ n; lon = q @ g; f.update(lat0=lat[0], lat1=lat[-1], lon0=lon[0], lon1=lon[-1], latabs0=abs(lat[0]), latabs1=abs(lat[-1]), dlat=lat[-1] - lat[0])
    f["lat_toward_path"] = abs(lat[0]) - abs(lat[-1])  # >0: moves toward the robot's route
    f["lat_min"] = np.abs(lat).min(); f["crosses_route_line"] = float(np.sign(lat[0]) != np.sign(lat[-1]))
    # in front of robot's route (0 < lon < goal dist) at some observed step
    f["ahead"] = float(((lon > 0) & (lon < np.linalg.norm(goal))).any())
    # relative velocity: closing speed, and time-to-CPA with constant velocities (extrapolated from observed span)
    rel0 = q[0] - rr[0]; relv = v - rv
    tc = -(rel0 @ relv) / (relv @ relv + 1e-9); tc = np.clip(tc, 0, 20); f["cpa"] = np.linalg.norm(rel0 + relv * tc); f["closing"] = -(rel0 @ relv) / (np.linalg.norm(rel0) + 1e-9)
    # heading of motion relative to the bearing to the robot (0 = walking straight at robot)
    mv = q[-1] - q[0]
    if np.linalg.norm(mv) > 0.05:
        to_r = rr[-1] - q[-1]; f["head_to_robot"] = abs(np.arctan2(mv[0] * to_r[1] - mv[1] * to_r[0], mv @ to_r))
        f["head_vs_robot_dir"] = abs(np.arctan2(mv[0] * rv[1] - mv[1] * rv[0], mv @ rv + 1e-9))  # 0 = same direction as robot, pi = oncoming
    # turning: change of heading of the person's track (first half vs second half)
    if len(t) >= 4:
        h = len(q) // 2; a, b = q[h] - q[0], q[-1] - q[h]
        if np.linalg.norm(a) > 0.03 and np.linalg.norm(b) > 0.03: f["turn"] = abs(np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b))
    return f

rows = []
for c in sorted(p.name for p in (SNS / "human_labels").iterdir() if (p / "common_answers.json").exists()):
    robot, people = clip_arrays(c); ca = json.loads((SNS / f"human_labels/{c}/common_answers.json").read_text())
    L = json.loads((SNS / f"prompts/{c}/{c}_localized_obj_coords.json").read_text())["goal_position"]; goal = np.array([float(L["center_x"]), float(L["center_y"])])
    for i in sorted(people):
        k = f"q_person_action_p{i}"
        if k not in ca: continue
        pr = np.zeros(5)
        for s, pp in zip(ca[k], ca[k + "_probabilities"]): pr[CLS[s]] = pp
        rows.append({"clip": c, "rec": int(c.split("_")[0]), "person": i, "label": int(pr.argmax()), "p_avoid": pr[0], "n_people": len(people), **feats(robot, people[i], goal)})
d = pd.DataFrame(rows)
recs = sorted(d.rec.unique(), key=lambda r: hashlib.sha256(f"p2r-rule-{r}".encode()).hexdigest())
dev_recs = set(recs[:8]); d["split"] = np.where(d.rec.isin(dev_recs), "dev", "test")
d.to_csv(P2R / "rule_features.csv", index=False)
print(d.groupby("split").label.value_counts().unstack(fill_value=0), "\nrecordings dev", sorted(dev_recs), "test", sorted(set(recs) - dev_recs))
