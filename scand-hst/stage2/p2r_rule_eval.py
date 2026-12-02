"""One-shot evaluation of frozen rule v2 (and the old crossing rule) against q_person_action on SNS dev and test recordings (people with >=2 observed steps use
first/last observed rows only for the crossing rule; v2 needs complete 10-row tracks and is scored on those)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from sns_verify_eval import SNS, clip_arrays
from p2r_data import P2R, rule_v2, rule_label

F = pd.read_csv(P2R / "rule_features.csv"); rows = []
for c in sorted(F["clip"].unique()):
    robot, people = clip_arrays(c); L = json.loads((SNS / f"prompts/{c}/{c}_localized_obj_coords.json").read_text())["goal_position"]; goal = np.array([float(L["center_x"]), float(L["center_y"])])
    for r in F[F["clip"] == c].itertuples():
        p = people[r.person]; ok = np.isfinite(p).all(); t = np.where(np.isfinite(p).all(1))[0]
        v2 = bool(rule_v2(robot[:, :2], p[:, :2])) if ok else np.nan
        old = bool(rule_label(robot[0, :2], goal, p[t[0], :2], p[t[-1], :2])) if len(t) >= 2 else np.nan
        rows.append({"clip": c, "person": r.person, "split": r.split, "label": r.label, "complete": bool(ok), "v2": v2, "old": old})
R = pd.DataFrame(rows); R = R[R.label.isin([0, 4])]; R["y"] = (R.label == 0)
def m(df, col):
    d = df[df[col].notna()]; p = d[col].astype(bool).values; y = d.y.values
    tp, fp, fn, tn = (p & y).sum(), (p & ~y).sum(), (~p & y).sum(), (~p & ~y).sum(); P = tp / max(tp + fp, 1); Rc = tp / max(tp + fn, 1)
    return dict(n=len(d), avoid=int(y.sum()), pred=int(p.sum()), P=round(P, 3), R=round(Rc, 3), F1=round(2 * P * Rc / max(P + Rc, 1e-9), 3), bal=round((Rc + tn / max(tn + fp, 1)) / 2, 3), acc=round((p == y).mean(), 3))
out = {}
for s in ("dev", "test"):
    for col in ("v2", "old"):
        out[f"{s}:{col}"] = m(R[R.split == s], col); print(s, col, out[f"{s}:{col}"])
for col in ("v2", "old"):
    out[f"test_complete136:{col}"] = m(R[(R.split == "test") & R.complete], col); print("test complete-track people", col, out[f"test_complete136:{col}"])
json.dump(out, open(P2R / "rule_v2_eval.json", "w"), indent=1); R.to_csv(P2R / "rule_v2_people.csv", index=False)
