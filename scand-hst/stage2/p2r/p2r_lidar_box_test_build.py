"""Option 2 (box-confirmed camera link) on top of option 3 (lidar gaps masked). Option 3 test set: SNS people with a verified/probable camera link AND an assigned lidar track, WITHOUT requiring the lidar track to cover all 10 frame times. A raw step with no lidar box within 0.25 s is
missing (NaN); a window row (10 -> 20 interpolation) is valid only if both neighbouring raw steps are valid; nothing is filled. Heading from motion over valid raw steps (+-2). People with fewer than 5 valid raw
steps are dropped. Labels: human vote distribution of q_robot_action_pN (argmax, ties to the lower class, flagged). Output stage2b/sns_lidar_gap/{sns_test_v1.npz, people_robot.csv}. The 117 fully covered people are
included unchanged (flag `full`). Hybrid only: STARS' edge graphs cannot mask missing steps."""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(_SELF.parents[1])); sys.path.insert(0, str(_SELF.parents[2] / "src"))
from scand_hst import match_core as mc
from common import OUT, WS
from sns_verify_eval import SNS

RAW_DT, T, TOL, MIN_STEPS = 0.2569, 20, 0.25e9, 5
CLS = {"avoiding": 0, "following": 1, "overtaking": 2, "yielding to": 3, "not considering": 4}
d = pd.read_json(WS / "scand-hst/reports/match_validation_sns_rows.json")
def st(r):
    if pd.notna(r.camera_assigned) and r.camera_cost <= 3.0 and pd.notna(r.agree):
        if r.camera_margin >= 0.3 and r.agree >= 0.7: return "verified"
        if r.agree >= 0.5: return "probable"
    return "other"
d["status"] = d.apply(st, axis=1); d["person"] = d.person.astype(int); m0 = d[d.status.isin(["verified", "probable"]) & d.lidar_assigned.notna()].copy(); m0["lidar"] = m0.lidar_assigned; m0["link"] = "matcher"
# option 2: people whose survey box confirms a camera track and whose lidar track is the unique candidate agreeing (>=0.7) with that camera track; added only if the matcher rules did not link them
bl = pd.read_csv(OUT / "sns_box_link.csv"); bl = bl[(bl.agree_box >= 0.7) & ((bl.second_agree < 0.5) | (bl.agree_box - bl.second_agree >= 0.2))]
m1 = d.merge(bl[["clip", "person", "lidar_box"]], on=["clip", "person"]); m1 = m1[~m1.status.isin(["verified", "probable"])].copy(); m1["lidar"] = m1.lidar_box; m1["link"] = "box"; m1["status"] = "box_linked"
d = pd.concat([m0, m1], ignore_index=True)
def heading(xy, ok):
    th = np.full(len(xy), np.nan); last = None
    for k in range(len(xy)):
        idx = [j for j in range(max(0, k - 2), min(len(xy) - 1, k + 2) + 1) if ok[j]]
        if len(idx) >= 2:
            dd = xy[idx[-1]] - xy[idx[0]]
            if np.linalg.norm(dd) >= 0.1: last = np.arctan2(dd[1], dd[0])
        th[k] = last if last is not None else 0.0
    return th
x = np.linspace(0, 9, T); i0 = np.floor(x).astype(int); i1 = np.minimum(i0 + 1, 9); w = (x - i0).astype(np.float32)
def interp(a, ok):  # a [10,3] (x,y,theta), ok [10] -> [20,3], valid [20]
    v = ok[i0] & ok[i1]; xy = a[i0, :2] * (1 - w[:, None]) + a[i1, :2] * w[:, None]
    c = np.cos(a[i0, 2]) * (1 - w) + np.cos(a[i1, 2]) * w; s = np.sin(a[i0, 2]) * (1 - w) + np.sin(a[i1, 2]) * w
    out = np.concatenate([xy, np.arctan2(s, c)[:, None]], 1).astype(np.float32); out[~v] = np.nan; return out, v
def interp_full(a):
    o, _ = interp(np.nan_to_num(a), np.ones(10, bool)); return o
wins, rows = [], []
for c, g in d.groupby("clip"):
    rec = int(c.split("_")[0]); rw = pd.read_parquet(WS / f"datasets/scand_stars_aligned/v0_pilot/sns_all/rows/{c}.parquet"); tq = np.sort(rw.bag_ns.unique()).astype(np.int64)
    ca = json.loads((SNS / f"human_labels/{c}/common_answers.json").read_text())
    if len(tq) != 10: continue
    x_, y_, a_ = mc.pose_at(rec, tq.astype(float)); c0, s0 = np.cos(a_[0]), np.sin(a_[0])
    loc = lambda ox, oy: np.stack([c0 * (ox - x_[0]) + s0 * (oy - y_[0]), -s0 * (ox - x_[0]) + c0 * (oy - y_[0])], 1)
    robot = np.concatenate([loc(x_, y_), np.unwrap(a_)[:, None] - a_[0]], 1).astype(np.float32); trk = mc.tracks(rec, "lidar"); ppl = []
    for r in g.itertuples():
        if f"q_robot_action_p{r.person}" not in ca: continue
        t, xy = trk[int(r.lidar)]; j = np.searchsorted(t, tq); near = np.minimum(np.abs(t[np.clip(j, 0, len(t) - 1)] - tq), np.abs(t[np.clip(j - 1, 0, len(t) - 1)] - tq))
        ok = (near <= TOL) & (tq >= t[0] - TOL) & (tq <= t[-1] + TOL)
        if ok.sum() < MIN_STEPS: continue
        p = loc(np.interp(tq, t, xy[:, 0]), np.interp(tq, t, xy[:, 1])); p[~ok] = 0; th = heading(p, ok); arr = np.concatenate([p, th[:, None]], 1).astype(np.float32)
        pr = np.zeros(5, np.float32)
        for s_, p_ in zip(ca[f"q_robot_action_p{r.person}"], ca[f"q_robot_action_p{r.person}_probabilities"]): pr[CLS[s_]] = p_
        ppl.append((r, arr, ok, pr))
    if ppl: wins.append((c, robot, ppl))
E_, P = len(wins), 21; robot = np.zeros((E_, T, 3), np.float32); pos = np.full((E_, P, T, 3), np.nan, np.float32); pv = np.zeros((E_, P), bool); pvs = np.zeros((E_, P, T), bool)
for e, (c, rb, ppl) in enumerate(wins):
    robot[e] = interp_full(rb)
    for k, (r, arr, ok, pr) in enumerate(ppl):
        o, v = interp(arr, ok); pos[e, k] = o; pv[e, k] = True; pvs[e, k] = v; mx = pr.max()
        rows.append({"clip": c, "recording": int(c.split("_")[0]), "person": int(r.person), "episode": e, "slot": k, "status": r.status, "link": r.link, "valid_raw_steps": int(ok.sum()), "full": int(ok.all()),
                     "label": int(pr.argmax()), "tie": int((pr == mx).sum() > 1), **{f"p{q}": float(pr[q]) for q in range(5)}})
dst = OUT / "sns_lidar_box"; dst.mkdir(exist_ok=True); t_s = np.tile(np.linspace(0, 9 * RAW_DT, T, dtype=np.float32), (E_, 1))
np.savez_compressed(dst / "sns_test_v1.npz", robot=robot, pos=pos, person_valid=pv, pos_valid=pvs, t_s=t_s, episode=np.array([w[0] for w in wins]))
m = pd.DataFrame(rows); m.to_csv(dst / "people_robot.csv", index=False)
old = pd.read_csv(OUT / "sns_lidar" / "people_robot.csv")
print("windows", E_, "people", len(m), "full", int(m.full.sum()), "partial", int((1 - m.full).sum()), "| recordings", m.recording.nunique(), "clips", m["clip"].nunique())
print("labels", np.bincount(m.label, minlength=5).tolist(), "partial-only", np.bincount(m[m.full == 0].label, minlength=5).tolist(), "valid raw steps (partial)", m[m.full == 0].valid_raw_steps.value_counts().sort_index().to_dict())
print("link counts", m.link.value_counts().to_dict(), "| new (box-linked) people by label", np.bincount(m[m.link == "box"].label, minlength=5).tolist(), "| valid steps of box-linked:", m[m.link == "box"].valid_raw_steps.value_counts().sort_index().to_dict())
