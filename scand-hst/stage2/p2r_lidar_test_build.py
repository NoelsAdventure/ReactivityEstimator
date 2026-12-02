"""Human q_person_action test with LIDAR trajectories: SNS people whose camera link is verified/probable (thresholds of match_stars.status_of, frozen on SNS) and that have an assigned
lidar track covering all 10 frame times (tolerance 0.25 s). Positions: lidar track at the 10 frame times, odom -> robot frame at frame 0; robot rows from odom at the same times.
Heading from motion (as the 2B training store); 10 -> 20 rows by linear interpolation, physical time 0..9*0.2569 s. Labels: hard q_person_action. Output: OUT/sns_lidar/."""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scand_hst import match_core as mc
KF = os.environ.get("S2_LIDAR_SOURCE", "nn") == "kf"  # Kalman-smoothed positions of the same detections (unify_kf_tracks)
if KF:
    from scand_hst.unify_kf_tracks import kf_tracks
from common import OUT, WS
from p2r_data import P2R, rule_v2

RAW_DT, T, TOL = 0.2569, 20, 0.25e9
d = pd.read_json(WS / "scand-hst/reports/match_validation_sns_rows.json")
def st(r):
    if pd.notna(r.camera_assigned) and r.camera_cost <= 3.0 and pd.notna(r.agree):
        if r.camera_margin >= 0.3 and r.agree >= 0.7: return "verified"
        if r.agree >= 0.5: return "probable"
    return "other"
d["status"] = d.apply(st, axis=1); d = d[d.status.isin(["verified", "probable"]) & d.lidar_assigned.notna()]
F = pd.read_csv(P2R / "rule_features.csv"); F["person"] = F.person.astype(str); d["person"] = d.person.astype(str)
d = d.merge(F[["clip", "person", "label", "split"]], on=["clip", "person"], how="left", validate="1:1")
def heading(xy):
    th = np.zeros(len(xy)); last = 0.0
    for k in range(len(xy)):
        a, b = max(0, k - 2), min(len(xy) - 1, k + 2); dd = xy[b] - xy[a]
        if np.linalg.norm(dd) >= 0.1: last = np.arctan2(dd[1], dd[0])
        th[k] = last
    return th
def interp(a):
    x = np.linspace(0, 9, T); i = np.arange(10)
    xy = np.stack([np.interp(x, i, a[:, k]) for k in range(2)], 1); c, s = np.interp(x, i, np.cos(a[:, 2])), np.interp(x, i, np.sin(a[:, 2]))
    return np.concatenate([xy, np.arctan2(s, c)[:, None]], 1).astype(np.float32)
wins, rows, skipped = [], [], 0
for c, g in d.groupby("clip"):
    rec = int(c.split("_")[0]); rw = pd.read_parquet(WS / f"datasets/scand_stars_aligned/v0_pilot/sns_all/rows/{c}.parquet"); tq = np.sort(rw.bag_ns.unique()).astype(np.int64)
    if len(tq) != 10: skipped += len(g); continue
    x_, y_, a_ = mc.pose_at(rec, tq.astype(float)); c0, s0 = np.cos(a_[0]), np.sin(a_[0])
    def loc(ox, oy): dx, dy = ox - x_[0], oy - y_[0]; return np.stack([c0 * dx + s0 * dy, -s0 * dx + c0 * dy], 1)
    robot = np.concatenate([loc(x_, y_), np.unwrap(a_)[:, None] - a_[0]], 1).astype(np.float32); trk = kf_tracks(rec) if KF else mc.tracks(rec, "lidar"); ppl = []
    for r in g.itertuples():
        if int(r.lidar_assigned) not in trk: skipped += 1; continue
        t, xy = trk[int(r.lidar_assigned)]; j = np.searchsorted(t, tq); near = np.minimum(np.abs(t[np.clip(j, 0, len(t) - 1)] - tq), np.abs(t[np.clip(j - 1, 0, len(t) - 1)] - tq))
        if (near > TOL).any() or tq.min() < t[0] - TOL or tq.max() > t[-1] + TOL: skipped += 1; continue
        p = loc(np.interp(tq, t, xy[:, 0]), np.interp(tq, t, xy[:, 1])); ppl.append((r, np.concatenate([p, heading(p)[:, None]], 1).astype(np.float32)))
    if not ppl: continue
    wins.append((c, robot, ppl))
E_, P = len(wins), 21
robot = np.zeros((E_, T, 3), np.float32); pos = np.full((E_, P, T, 3), np.nan, np.float32); pv = np.zeros((E_, P), bool); raw_rule = []
for e, (c, rb, ppl) in enumerate(wins):
    robot[e] = interp(rb)
    for k, (r, tr) in enumerate(ppl):
        pos[e, k] = interp(tr); pv[e, k] = True
        rows.append({"clip": c, "recording": int(c.split("_")[0]), "person": r.person, "episode": e, "slot": k, "status": r.status, "label": int(r.label), "split": r.split,
                     "rule_v2_lidar": int(rule_v2(rb[:, :2], tr[:, :2]))})
t_s = np.tile(np.linspace(0, 9 * RAW_DT, T, dtype=np.float32), (E_, 1)); (OUT / "sns_lidar").mkdir(exist_ok=True)
np.savez_compressed(OUT / "sns_lidar/sns_test_v1.npz", robot=robot, pos=pos, person_valid=pv, pos_valid=np.repeat(pv[:, :, None], T, 2), t_s=t_s, episode=np.array([w[0] for w in wins]))
m = pd.DataFrame(rows); m.to_csv(OUT / "sns_lidar/people.csv", index=False)
print("windows", E_, "people", len(m), "skipped (gap/no frames)", skipped); print(m.groupby("split").label.value_counts().unstack(fill_value=0))
