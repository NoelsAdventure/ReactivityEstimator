"""Shared pieces for the human-label estimator study (plan: Improve the human-label estimators). Unit of generalisation = recording (13 recordings, 117 lidar-linked SNS people).
Outer folds = the P2a folds of abl_probe.py (sorted recordings, ur[i::5]); inner dev inside an outer-train fold = every 4th remaining recording; the inner dev alone selects epochs and
hyper-parameters. Directions: robot (5-class STARS labels; human = q_robot_action; headline F1_3) and person (avoid vs rest: rule-v2 labels on STARS windows; human = q_person_action avoid; AUROC,
avoid F1, balanced accuracy)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from common import OUT, load_store, metrics, split_indices, target_nodes
from p2r_data import R2_CPA  # noqa: F401  (rule v2 constants live there)

D = OUT / "sns_lidar"
if not D.exists(): D = OUT.parent.parent / "v1_stage2b/stage2b/sns_lidar"   # 2A output dir has no lidar survey set; only the label tables are read here
robot_meta = pd.read_csv(D / "people_robot.csv"); person_meta = pd.read_csv(D / "people.csv")
assert (robot_meta[["clip", "person", "episode", "slot"]].values == person_meta[["clip", "person", "episode", "slot"]].values).all()
RECS, CLIPS = robot_meta["recording"].values, robot_meta["clip"].values
SOFT = robot_meta[["p0", "p1", "p2", "p3", "p4"]].values.astype(np.float32)
Y_H = {"robot": robot_meta["label"].values.astype(int), "person": (person_meta["label"].values == 0).astype(int)}
_store = None


def store():
    global _store
    if _store is None:
        s = load_store(); sp = split_indices(s); rule = np.load(OUT.parent / "rule_v2.npy")
        r = {k: target_nodes(s, sp[k]) for k in ("train", "dev", "test")}
        _store = (s, sp, {"robot": {k: r[k][2] for k in r}, "person": {k: rule[r[k][0], r[k][1]].astype(int) for k in r}}, r)
    return _store


def outer_folds():
    ur = np.array(sorted(np.unique(RECS))); out = []
    for i in range(5):
        te = ur[i::5]; rest = np.array([x for x in ur if x not in te]); dv = rest[::4]
        m_te, m_dv = np.isin(RECS, te), np.isin(RECS, dv); out.append((np.where(~m_te & ~m_dv)[0], np.where(m_dv)[0], np.where(m_te)[0]))
    for tr, dv, te in out:  # recordings disjoint across the three parts
        assert not (set(RECS[tr]) & set(RECS[te])) and not (set(RECS[dv]) & set(RECS[te])) and not (set(RECS[tr]) & set(RECS[dv]))
    return out


def auroc(y, s):
    y = np.asarray(y); s = np.asarray(s); pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0: return float("nan")
    r = pd.Series(np.concatenate([pos, neg])).rank().values; return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def score(direction, y, probs):
    """robot: probs [n,5] -> F1_3, accuracy. person: probs [n,2] -> AUROC, avoid F1, balanced accuracy, accuracy."""
    pred = probs.argmax(1)
    if direction == "robot":
        m = metrics(y, pred); return {"F1_3": m["macro_F1_3"], "acc": m["accuracy"]}
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    f1 = 2 * tp / max(2 * tp + fp + fn, 1); bal = 0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1))
    return {"AUROC": auroc(y, probs[:, 1]), "avoid_F1": f1, "bal_acc": bal, "acc": (tp + tn) / len(y)}


_B = None


def boot_ci(direction, y, probs, key, n=1000):
    global _B
    if _B is None:
        uc = np.unique(CLIPS); rng = np.random.default_rng(0)
        _B = [np.concatenate([np.where(CLIPS == c)[0] for c in rng.choice(uc, len(uc))]) for _ in range(n)]
    v = [score(direction, y[ix], probs[ix])[key] for ix in _B]; v = [x for x in v if np.isfinite(x)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
