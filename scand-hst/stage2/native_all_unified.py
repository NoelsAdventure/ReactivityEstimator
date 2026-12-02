"""UNIFIED survey windows for ALL 399 people: each person's trajectory comes from the best source available for that person.
tier fused        (202 people): camera + LiDAR Kalman track (the fused windows, scand_hst/fuse_tracks.py)
tier camera only   (68 people): the same Kalman filter fed only our own camera foot points (survey-box-confirmed camera track, no LiDAR link; at least 3 observed steps)
tier native only  (129 people): the survey's own (PHALP) positions, unfiltered (no usable camera track, about 3 observed steps)
A LiDAR-only tier does not exist: a LiDAR track is only ever linked through a camera track. People, slots, labels and cues stay those of the 399-person native table.
Output: v1_stage2f/stage2u/sns_native_all (masked) and sns_native_all_filled, each with sns_test_v1.npz, people.csv (native rows + tier) and cues.npz; run folders are linked in so the usual scripts work with S2_OUT=.../stage2u.
Usage: python stage2/native_all_unified.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scand_hst import match_core as mc
from scand_hst.fuse_tracks import fused
from common import WS

B = WS / "datasets/scand_stars_aligned"; N = B / "v1_stage2/stage2a"; F = B / "v1_stage2f/stage2f"; OUTD = B / "v1_stage2f/stage2u"; T = 20; MIN_STEPS = 3
nat = pd.read_csv(N / "sns_native_all/people.csv"); fus = pd.read_csv(F / "sns_native_all/people.csv"); lk = pd.read_csv(B / "v1_stage2b/stage2b/sns_box_link.csv")[["clip", "person", "truth"]]
nm = {d: np.load(N / d / "sns_test_v1.npz") for d in ("sns_native_all", "sns_native_all_filled")}; fm = {d: np.load(F / d / "sns_test_v1.npz") for d in ("sns_native_all", "sns_native_all_filled")}
nat["person"] = nat.person.astype(int); fus["person"] = fus.person.astype(int); lk["person"] = lk.person.astype(int)
fkey = {(r.clip, r.person): (r.episode, r.slot) for r in fus.itertuples()}; lkey = {(r.clip, r.person): r.truth for r in lk.itertuples()}
pos = {d: nm[d]["pos"].copy() for d in nm}; pv = {d: nm[d]["pos_valid"].copy() for d in nm}; tier = []
def heading(xy):
    th = np.zeros(len(xy)); last = 0.0
    for k in range(len(xy)):
        a, b = max(0, k - 2), min(len(xy) - 1, k + 2); d = xy[b] - xy[a]
        if np.linalg.norm(d) >= 0.1: last = np.arctan2(d[1], d[0])
        th[k] = last
    return th
rowsc = {}
for q in nat.itertuples():
    k = (q.clip, q.person)
    if k in fkey:
        e2, s2 = fkey[k]
        for d in pos: pos[d][q.episode, q.slot] = fm[d]["pos"][e2, s2]; pv[d][q.episode, q.slot] = fm[d]["pos_valid"][e2, s2]
        tier.append("fused"); continue
    if k in lkey and np.isfinite(lkey[k]):
        rw = pd.read_parquet(B / f"v0_pilot/sns_all/rows/{q.clip}.parquet"); tq = np.sort(rw.bag_ns.unique()).astype(np.int64)
        if len(tq) == 10:
            x_, y_, a_ = mc.pose_at(int(q.recording), tq.astype(float)); c0, s0 = np.cos(a_[0]), np.sin(a_[0])
            xy, nc, nl = fused(int(q.recording), lkey[k], -1, tq); ok = np.isfinite(xy[:, 0])
            if ok.sum() >= MIN_STEPS:
                o = xy - [x_[0], y_[0]]; pts = np.stack([c0 * o[:, 0] + s0 * o[:, 1], -s0 * o[:, 0] + c0 * o[:, 1]], 1); fr = np.arange(10) * (T - 1) / 9; r_ = np.arange(T)
                inside = (r_ >= fr[ok].min() - 1e-9) & (r_ <= fr[ok].max() + 1e-9); xyw = np.stack([np.interp(r_, fr[ok], pts[ok, 0]), np.interp(r_, fr[ok], pts[ok, 1])], 1); hd = heading(xyw); arr = np.concatenate([xyw, hd[:, None]], 1).astype(np.float32)
                pos["sns_native_all_filled"][q.episode, q.slot] = arr; pos["sns_native_all"][q.episode, q.slot] = np.where(inside[:, None], arr, np.nan)
                pv["sns_native_all_filled"][q.episode, q.slot] = True; pv["sns_native_all"][q.episode, q.slot] = inside
                tier.append("camera only"); continue
    tier.append("native only")
nat["tier"] = tier
for d in nm:
    O = OUTD / d; O.mkdir(parents=True, exist_ok=True); z = nm[d]
    np.savez_compressed(O / "sns_test_v1.npz", robot=z["robot"], pos=pos[d], person_valid=z["person_valid"], pos_valid=pv[d], t_s=z["t_s"], episode=z["episode"]); nat.to_csv(O / "people.csv", index=False)
    np.savez_compressed(O / "cues.npz", **{k: np.load(N / d / "cues.npz")[k] for k in ("skel", "head", "body")})
(OUTD / "humanlabel").mkdir(exist_ok=True)
print(nat.groupby("tier").agg(people=("person", "size"), avoid=("person_action_label", lambda x: int((x == 0).sum()))).to_string())
