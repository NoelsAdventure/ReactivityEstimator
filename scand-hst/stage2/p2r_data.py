"""Person -> robot heuristic labels (Stage 3.1 weak-label baseline) and the human q_person_action test labels.

Rule = SNS public heuristic (datasets/socialnav_sub/socialnavsub/run_heuristic.py, `compute_obstructing_path`): a person is 'avoiding' when the segment
from their first to their last position crosses the segment robot-start -> goal (strict orientation test), otherwise 'not considering'. The repo applies the
same answer to q_robot_action and q_person_action; it is a two-class obstruction rule, NOT the five-class STARS generator and NOT verified as directional.
Frame: robot frame of step 0 (STARS goal_position and SNS goal_position are both in it; checked below by robot-displacement vs goal bearing).
"""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from common import OUT, load_store

WS = Path(__file__).resolve().parents[2]
P2R = WS / "datasets/scand_stars_aligned/v1_stage2/stage3_p2r"
SNS = WS / "datasets/socialnav_sub/data"


def _orient(a, b, c):
    return (b[..., 1] - a[..., 1]) * (c[..., 0] - b[..., 0]) - (b[..., 0] - a[..., 0]) * (c[..., 1] - b[..., 1])


def crosses(p1, p2, p3, p4):
    """Port of lines_intersect (strict: touching/collinear counts as no intersection). Arrays [...,2]."""
    o1, o2, o3, o4 = _orient(p1, p2, p3), _orient(p1, p2, p4), _orient(p3, p4, p1), _orient(p3, p4, p2)
    return (o1 * o2 < 0) & (o3 * o4 < 0)


def rule_label(robot0, goal, first, last):
    """1 = avoid (obstructing), 0 = not_consider. All inputs [...,2] in the robot step-0 frame."""
    return crosses(robot0, goal, first, last)


def stars_goals(store):
    g = {}
    for f in glob.glob(str(WS / "datasets/stars_release/dataset_split/*/ssub/*/episode_*.json")):
        d = json.load(open(f)); g[d["episode_name"]] = d["goal_position"]
    return np.array([g[e] for e in store["episode"]], np.float32)


def stars_rule(store, goals):
    pos, pv = store["pos"], store["person_valid"]
    lab = rule_label(store["robot"][:, None, 0, :2], goals[:, None], pos[:, :, 0, :2], pos[:, :, -1, :2])
    return np.where(pv, lab, False), pv


if __name__ == "__main__":
    s = load_store(); g = stars_goals(s); lab, pv = stars_rule(s, g)
    # frame sanity: robot displacement bearing vs goal bearing
    d = s["robot"][:, -1, :2] - s["robot"][:, 0, :2]
    cosang = (d * g).sum(1) / (np.linalg.norm(d, axis=1) * np.linalg.norm(g, axis=1) + 1e-9)
    print("STARS windows: median cos(robot displacement, goal) =", float(np.median(cosang)), "| frac>0:", float((cosang > 0).mean()))
    print("rule avoid people:", int(lab.sum()), "of", int(pv.sum()), "| released 5-class label counts among rule-avoid:",
          np.bincount(s["label"][lab & pv].astype(int), minlength=5).tolist(), "| among rule-not:", np.bincount(s["label"][~lab & pv].astype(int), minlength=5).tolist())
    np.savez_compressed(P2R / "stars_goal_rule.npz", goal=g, rule=lab, person_valid=pv)


# ---- rule v2 (frozen): geometric proximity rule designed on SNS dev recordings (stage3_p2r/rule_features.csv, split=dev), see p2r_rule_eval.py ----
R2_CPA, R2_CLOSE, R2_HORIZON = 1.75, 0.1, 20


def rule_v2(robot_xy, person_xy):
    """robot_xy [...,10,2], person_xy [...,10,2] on 10 consecutive rows, step-0 frame, all rows observed. avoid iff predicted constant-velocity closest approach
    (horizon 20 steps) < 1.75 m AND the person is closing on the robot faster than 0.1 m per step. Velocities = (last - first) / 9 steps."""
    n = robot_xy.shape[-2] - 1
    rv = (robot_xy[..., -1, :] - robot_xy[..., 0, :]) / n; pv = (person_xy[..., -1, :] - person_xy[..., 0, :]) / n
    rel0 = person_xy[..., 0, :] - robot_xy[..., 0, :]; relv = pv - rv
    tc = np.clip(-(rel0 * relv).sum(-1) / ((relv * relv).sum(-1) + 1e-9), 0, R2_HORIZON)
    cpa = np.linalg.norm(rel0 + relv * tc[..., None], axis=-1)
    closing = -(rel0 * relv).sum(-1) / (np.linalg.norm(rel0, axis=-1) + 1e-9)
    return (cpa < R2_CPA) & (closing > R2_CLOSE)
