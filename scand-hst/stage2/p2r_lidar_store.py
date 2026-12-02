"""Stage 2B store `lidar_m`: the same STARS windows, but each person's trajectory is OUR lidar track (verified or probable link) instead of the released one.

Cohort: people with status verified or probable in v1_match/person_matches.parquet that have a lidar track covering all 20 row times (interpolated, gap tolerance
0.25 s, no extrapolation). Unlinked people are dropped from the window (no fabricated trajectories); windows without any such person are dropped. Robot rows are the
released STARS robot rows (exact odom samples). Person xy: odom -> robot frame at the episode's first row. Heading: direction of motion over +-2 rows, held when the
displacement is under 0.1 m (the released STARS headings are also motion-derived). Splits, recording groups and the controlled split are inherited from the full store.
Output: v1_stage2b/{stage2_v1.npz, episodes.parquet, norm_controlled.json, people.csv}. Rule-v2 avoid labels (rows 0..9, lidar tracks) go in people.csv and rule_v2.npy.
"""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scand_hst import match_core as mc
from common import WS, load_store
from p2r_data import rule_v2

KF = os.environ.get("S2_LIDAR_SOURCE", "nn") == "kf"  # kf: Kalman-smoothed positions of the same detections (unify_kf_tracks); output goes to v1_stage2k
if KF:
    from scand_hst.unify_kf_tracks import kf_tracks
M = WS / "datasets/scand_stars_aligned/v1_match"; OUT2B = WS / "datasets/scand_stars_aligned" / ("v1_stage2k" if KF else "v1_stage2b"); OUT2B.mkdir(exist_ok=True)
full = load_store(); ep_full = pd.read_parquet(WS / "datasets/scand_stars_aligned/v1_stage2/episodes.parquet")
al = pd.read_parquet(M / "episode_alignment.parquet").set_index("episode"); pm = pd.read_parquet(M / "person_matches.parquet")
pm = pm[pm.status.isin(["verified", "probable"]) & pm.lidar_assigned.notna()]
row_of = {e: i for i, e in enumerate(full["episode"])}
T = 20; TOL = 0.25e9
def heading(xy):
    th = np.zeros(len(xy)); last = 0.0
    for k in range(len(xy)):
        a, b = max(0, k - 2), min(len(xy) - 1, k + 2); d = xy[b] - xy[a]
        if np.linalg.norm(d) >= 0.1: last = np.arctan2(d[1], d[0])
        th[k] = last
    return th
keep, recs, stats = [], [], {"linked": len(pm), "no_episode": 0, "gap": 0, "ok": 0}
for e, g in pm.groupby("episode"):
    if e not in row_of or e not in al.index: stats["no_episode"] += len(g); continue
    a = al.loc[e]; rec = int(a.recording); tq = np.array(json.loads(a.row_t_ns), np.int64); i = row_of[e]
    x0, y0, a0 = mc.odom(rec)[1][int(a.start_odom_idx)], mc.odom(rec)[2][int(a.start_odom_idx)], mc.odom(rec)[3][int(a.start_odom_idx)]
    c, s = np.cos(a0), np.sin(a0); trk = kf_tracks(rec) if KF else mc.tracks(rec, "lidar")
    for r in g.itertuples():
        if int(r.lidar_assigned) not in trk: stats["gap"] += 1; continue
        t, xy = trk[int(r.lidar_assigned)]
        j = np.searchsorted(t, tq); near = np.minimum(np.abs(t[np.clip(j, 0, len(t) - 1)] - tq), np.abs(t[np.clip(j - 1, 0, len(t) - 1)] - tq))
        if (near > TOL).any() or tq.min() < t[0] - TOL or tq.max() > t[-1] + TOL: stats["gap"] += 1; continue
        o = np.stack([np.interp(tq, t, xy[:, 0]), np.interp(tq, t, xy[:, 1])], 1) - [x0, y0]
        loc = np.stack([c * o[:, 0] + s * o[:, 1], -s * o[:, 0] + c * o[:, 1]], 1)
        keep.append((e, i, r.person, np.concatenate([loc, heading(loc)[:, None]], 1).astype(np.float32), r.status, r.label)); stats["ok"] += 1
eps = sorted({k[0] for k in keep}); idx = {e: n for n, e in enumerate(eps)}; N = len(eps); P = 21
src = np.array([row_of[e] for e in eps])
pos = np.full((N, P, T, 3), np.nan, np.float32); pv = np.zeros((N, P), bool); pid = np.full((N, P), -1, np.int64); lab = np.full((N, P), -1, np.int8); cnt = np.zeros(N, int); rows = []
CL = ["avoid", "follow", "overtake", "yield", "not_consider"]
for e, i, p, tr, st, lb in keep:
    n = idx[e]; k = cnt[n]; cnt[n] += 1; pos[n, k] = tr; pv[n, k] = True; pid[n, k] = int(p); lab[n, k] = CL.index(lb)
    rows.append({"episode": e, "row": n, "slot": k, "person": p, "status": st, "released_label": lb})
out = {k: full[k][src] for k in ("episode", "recording", "robot", "t_s", "time_measured")}
np.savez_compressed(OUT2B / "stage2_v1.npz", **out, pos=pos, pos_valid=np.repeat(pv[:, :, None], T, 2), person_valid=pv, person_id=pid, label=lab)
epd = ep_full.iloc[src].reset_index(drop=True); epd.to_parquet(OUT2B / "episodes.parquet")
rule = rule_v2(out["robot"][:, None, :10, :2], pos[:, :, :10, :2]) & pv; np.save(OUT2B / "rule_v2.npy", rule)
tr = epd.controlled_split.eq("train").values; v = pv[tr][..., None] & np.ones((1, 1, T), bool); xy = pos[tr][..., :2][np.broadcast_to(v, pos[tr].shape[:3])]
(OUT2B / "norm_controlled.json").write_text(json.dumps({"fit_on": "controlled train only (lidar store)", "n_episodes": int(tr.sum()), "pos_xy_mean": xy.mean(0).tolist(), "pos_xy_std": xy.std(0).tolist()}, indent=1))
pd.DataFrame(rows).to_csv(OUT2B / "people.csv", index=False)
print(stats, "| windows", N, "people", int(pv.sum()), "| per split (windows/people):", {s: (int((epd.controlled_split == s).sum()), int(pv[epd.controlled_split.values == s].sum())) for s in ("train", "dev", "test")})
print("rule v2 avoid (lidar):", {s: [int(rule[epd.controlled_split.values == s].sum()), int(pv[epd.controlled_split.values == s].sum())] for s in ("train", "dev", "test")})
