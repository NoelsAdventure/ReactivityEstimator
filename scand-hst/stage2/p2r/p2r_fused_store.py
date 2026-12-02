"""Stage 2F stores: the same STARS windows, but each matched person's trajectory is the FUSED camera + LiDAR Kalman track (scand_hst/fuse_tracks.py: one past-only constant-velocity filter per linked identity, taking the LiDAR
detection centres AND our own camera foot points). Cohort: people with status verified or probable that have both a camera and a LiDAR track and at least MIN_ROWS of the 20 rows observed by the causal read-out (no read-out
older than 0.5 s after the last update, no extrapolation). Window frame = robot frame at the episode's first odom sample (as the LiDAR store). Two stores with identical people and splits:
  v1_stage2f         masked - positions NaN (pos_valid False) where the filter has no read-out (hybrid only)
  v1_stage2f_filled  filled - internal gaps linearly interpolated, ends held (needed by STARS); filled rows flagged in fill_mask.npy
Heading: direction of motion over +-2 rows, held when the displacement is under 0.1 m. Rule-v2 avoid labels (rows 0..9) are computed on the filled positions for both. Usage: python stage2/p2r/p2r_fused_store.py"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(_SELF.parents[1])); sys.path.insert(0, str(_SELF.parents[2] / "src"))
from scand_hst import match_core as mc
from scand_hst.fuse_tracks import fused
from common import WS, load_store
from p2r_data import rule_v2

B = WS / "datasets/scand_stars_aligned"; MIN_ROWS = 10; T = 20; P = 21; CL = ["avoid", "follow", "overtake", "yield", "not_consider"]
full = load_store(); ep_full = pd.read_parquet(B / "v1_stage2/episodes.parquet"); row_of = {e: i for i, e in enumerate(full["episode"])}
al = pd.read_parquet(B / "v1_match/episode_alignment.parquet").set_index("episode"); pm = pd.read_parquet(B / "v1_match/person_matches.parquet")
pm = pm[pm.status.isin(["verified", "probable"]) & pm.lidar_assigned.notna() & pm.camera_assigned.notna()]


def heading(xy):
    th = np.zeros(len(xy)); last = 0.0
    for k in range(len(xy)):
        a, b = max(0, k - 2), min(len(xy) - 1, k + 2); dd = xy[b] - xy[a]
        if np.linalg.norm(dd) >= 0.1: last = np.arctan2(dd[1], dd[0])
        th[k] = last
    return th


keep = []; stats = {"linked_both": len(pm), "no_episode": 0, "too_few_rows": 0, "ok": 0}
for e, g in pm.groupby("episode"):
    if e not in row_of or e not in al.index: stats["no_episode"] += len(g); continue
    a = al.loc[e]; rec = int(a.recording); tq = np.array(json.loads(a.row_t_ns), np.int64); i = row_of[e]; od = mc.odom(rec); k0 = int(a.start_odom_idx)
    x0, y0, a0 = od[1][k0], od[2][k0], od[3][k0]; c, s = np.cos(a0), np.sin(a0)
    for r in g.itertuples():
        xy, nc, nl = fused(rec, r.camera_assigned, r.lidar_assigned, tq); ok = np.isfinite(xy[:, 0])
        if ok.sum() < MIN_ROWS: stats["too_few_rows"] += 1; continue
        o = xy - [x0, y0]; loc = np.stack([c * o[:, 0] + s * o[:, 1], -s * o[:, 0] + c * o[:, 1]], 1); loc[~ok] = np.nan
        r_ = np.arange(T); filled = np.stack([np.interp(r_, r_[ok], loc[ok, 0]), np.interp(r_, r_[ok], loc[ok, 1])], 1)
        keep.append((e, i, int(r.person), loc, filled, ok, r.status, r.label)); stats["ok"] += 1
eps = sorted({k[0] for k in keep}); idx = {e: n for n, e in enumerate(eps)}; N = len(eps); src = np.array([row_of[e] for e in eps])
pos_m = np.full((N, P, T, 3), np.nan, np.float32); pos_f = pos_m.copy(); pv = np.zeros((N, P), bool); pvalid = np.zeros((N, P, T), bool); pid = np.full((N, P), -1, np.int64); lab = np.full((N, P), -1, np.int8); fm = np.zeros((N, P, T), bool); cnt = np.zeros(N, int); rows = []
for e, i, p, xy, filled, ok, st, lb in keep:
    n = idx[e]; k = cnt[n]
    if k >= P: continue
    cnt[n] += 1; hd = heading(filled); pos_f[n, k] = np.concatenate([filled, hd[:, None]], 1); pos_m[n, k, :, :2] = xy; pos_m[n, k, :, 2] = hd; pos_m[n, k][~ok] = np.nan
    pv[n, k] = True; pvalid[n, k] = ok; fm[n, k] = ~ok; pid[n, k] = p; lab[n, k] = CL.index(lb); rows.append({"episode": e, "row": n, "slot": k, "person": p, "status": st, "released_label": lb, "rows_observed": int(ok.sum())})
base = {k: full[k][src] for k in ("episode", "recording", "robot", "t_s", "time_measured")}
epd = ep_full.iloc[src].reset_index(drop=True); rule = rule_v2(base["robot"][:, None, :10, :2], pos_f[:, :, :10, :2]) & pv
for name, pos, pval in (("v1_stage2f", pos_m, pvalid), ("v1_stage2f_filled", pos_f, np.repeat(pv[:, :, None], T, 2))):
    O = B / name; O.mkdir(exist_ok=True)
    np.savez_compressed(O / "stage2_v1.npz", **base, pos=pos, pos_valid=pval, person_valid=pv, person_id=pid, label=lab)
    epd.to_parquet(O / "episodes.parquet"); np.save(O / "rule_v2.npy", rule); np.save(O / "fill_mask.npy", fm); pd.DataFrame(rows).to_csv(O / "people.csv", index=False)
    tr = epd.controlled_split.eq("train").values; v = pv[tr][..., None] & np.ones((1, 1, T), bool); xy_ = pos[tr][..., :2][np.broadcast_to(v, pos[tr].shape[:3])]; xy_ = xy_[np.isfinite(xy_).all(1)]
    (O / "norm_controlled.json").write_text(json.dumps({"fit_on": "controlled train only (fused store)", "n_episodes": int(tr.sum()), "pos_xy_mean": xy_.mean(0).tolist(), "pos_xy_std": xy_.std(0).tolist()}, indent=1))
print(stats, "episodes", N, "people", int(pv.sum()), "split people", {s: int(pv[epd.controlled_split.eq(s).values].sum()) for s in ("train", "dev", "test")}, "mean observed rows", np.mean([r["rows_observed"] for r in rows]).round(1))
