"""people_robot.csv for a window set built by p2r_lidar_test_build.py (S2_OUT/sns_lidar): robot-action vote fractions p0..p4 and hard label (argmax, ties to the lower class, flagged) from the survey's q_robot_action,
same rows and order as people.csv. Checks the labels against the original 117-person file when it exists."""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(_SELF.parents[1]))
from common import OUT, WS
from sns_verify_eval import SNS
CLS = {"avoiding": 0, "following": 1, "overtaking": 2, "yielding to": 3, "not considering": 4}
m = pd.read_csv(OUT / "sns_lidar" / "people.csv").rename(columns={"label": "person_action_label"}); rows = []
for r in m.itertuples():
    ca = json.loads((SNS / f"human_labels/{r.clip}/common_answers.json").read_text()); pr = np.zeros(5, np.float32)
    for s_, p_ in zip(ca[f"q_robot_action_p{r.person}"], ca[f"q_robot_action_p{r.person}_probabilities"]): pr[CLS[s_]] = p_
    rows.append({"clip": r.clip, "recording": r.recording, "person": r.person, "episode": r.episode, "slot": r.slot, "status": r.status, "split": r.split, "rule_v2_lidar": r.rule_v2_lidar, **{f"p{q}": float(pr[q]) for q in range(5)}, "label": int(pr.argmax()), "tie": int((pr == pr.max()).sum() > 1)})
R = pd.DataFrame(rows); R.to_csv(OUT / "sns_lidar" / "people_robot.csv", index=False); P = m.rename(columns={"person_action_label": "label"}); P.to_csv(OUT / "sns_lidar" / "people.csv", index=False)
old = WS / "datasets/scand_stars_aligned/v1_stage2b/stage2b/sns_lidar/people_robot.csv"
if old.exists() and OUT != old.parents[1]:
    o = pd.read_csv(old); j = o.merge(R, on=["clip", "person"], suffixes=("_old", "_kf")); print("people", len(R), "| same people as the original set:", len(j), "| robot-action labels identical:", float((j.label_old == j.label_kf).mean()))
print("robot-action support", np.bincount(R.label, minlength=5).tolist(), "| person-action avoid", int((P.label == 0).sum()))
