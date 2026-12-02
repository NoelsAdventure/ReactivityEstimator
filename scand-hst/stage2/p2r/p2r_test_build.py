"""Human person->robot test: same 136 people / 55 clips as the robot->person test, labels from q_person_action_pN (vote distributions), rule labels from the
SNS obstruction heuristic on the same tracks. Writes stage3_p2r/p2r_test.csv (+ npz arrays)."""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(_SELF.parents[1]))
from common import OUT
from p2r_data import P2R, SNS, rule_label

CLS = {"avoiding": 0, "following": 1, "overtaking": 2, "yielding to": 3, "not considering": 4}
z = np.load(OUT / "sns_test/sns_test_v1.npz"); meta = pd.read_csv(OUT / "sns_test/people.csv")
clips = list(z["episode"]); rows = []
goal = np.zeros((len(clips), 2), np.float32)
for e, c in enumerate(clips):
    j = json.loads((SNS / f"prompts/{c}/{c}_localized_obj_coords.json").read_text())["goal_position"]; goal[e] = [float(j["center_x"]), float(j["center_y"])]
d = z["robot"][:, -1, :2] - z["robot"][:, 0, :2]
print("SNS clips: median cos(robot displacement, goal) =", float(np.median((d * goal).sum(1) / (np.linalg.norm(d, axis=1) * np.linalg.norm(goal, axis=1) + 1e-9))))
for r in meta.itertuples():
    ca = json.loads((SNS / f"human_labels/{r.clip}/common_answers.json").read_text()); k = f"q_person_action_p{r.person}"
    pr = np.zeros(5, np.float32)
    for s, p in zip(ca[k], ca[k + "_probabilities"]): pr[CLS[s]] = p
    p = z["pos"][r.episode, r.slot]
    rule = bool(rule_label(z["robot"][r.episode, 0, :2], goal[r.episode], p[0, :2], p[-1, :2]))
    rows.append({"clip": r.clip, "recording": r.recording, "person": r.person, "episode": r.episode, "slot": r.slot, "label": int(pr.argmax()), "tie": int((pr == pr.max()).sum() > 1),
                 "n_answers": int(ca[k + "_n_answers"]), **{f"p_{n}": float(pr[i]) for i, n in enumerate(["avoid", "follow", "overtake", "yield", "not_consider"])}, "rule_avoid": int(rule),
                 "robot_action_label": int(r.label)})
t = pd.DataFrame(rows); t.to_csv(P2R / "p2r_test.csv", index=False); np.save(P2R / "p2r_test_goal.npy", goal)
names = ["avoid", "follow", "overtake", "yield", "not_consider"]
print("q_person_action hard labels:", {n: int((t.label == i).sum()) for i, n in enumerate(names)}, "| ties", int(t.tie.sum()), "| rule avoid:", int(t.rule_avoid.sum()))
print("agreement of q_person_action with q_robot_action hard label:", float((t.label == t.robot_action_label).mean()))
print(pd.crosstab(t.label.map(dict(enumerate(names))), t.rule_avoid.map({0: "rule: not", 1: "rule: avoid"})))
