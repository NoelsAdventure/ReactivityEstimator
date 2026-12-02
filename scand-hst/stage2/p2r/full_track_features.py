"""Can the longer camera track (before/after the 2.3 s labelled clip) tell avoiders better than the clip alone? For survey people with a linked full track
(timeline_all399/obs.parquet from full_track_straightness.py), features in the odom frame with the robot pose from odometry (match_core.pose_at), positions
resampled every 0.25 s and smoothed over 1 s. t = 0 at the clip start, clip ends at ~2.3 s.
  pre_cpa   : closest approach predicted at t = 0 from the last 1.5 s BEFORE the clip (constant velocity of person and robot, horizon 5 s)
  act_min   : actual minimum person-robot distance from t = 0 to t = 5 s (track permitting)
  gain      : act_min - pre_cpa  (> 0: the person ended up farther from the robot than their earlier course predicted = deviated away)
  dev       : |actual - predicted| person position 2 s after t = 0 (how much they left their earlier straight course)
  dmin_all  : minimum distance over the whole track piece
Reports AUROC (avoid vs not, survey majority labels) on the people where each feature exists, and the same for clip-only features (rule-v3 + veto call,
clip closest approach) on the same people. Output reports/full_track_features.{csv,json}.
Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; SNS_DIR=sns_native_all_filled PYTHONPATH=src:stage2 python stage2/p2r/full_track_features.py"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
from pathlib import Path
_s = Path("stage2/scenario_heuristic.py").read_text(); exec(_s.split("GA, GB, GC")[0].replace("Path(__file__)", 'Path("stage2/scenario_heuristic.py").resolve()'))
from sklearn.metrics import roc_auc_score
from scand_hst import match_core as mc
Bp = Path("/home/nail/Noel/social-nav/datasets/scand_stars_aligned"); obs = pd.read_parquet(Bp / "v1_stage2/timeline_all399/obs.parquet")
G = {k: d.sort_values("t_ns") for k, d in obs.groupby(["clip", "person"])}
bf = np.full(N, np.nan)
for i, (e, s_) in enumerate(zip(ee, ss)):
    ob = np.where(bok[e, s_])[0]
    if len(ob): j = ob[-1]; p_ = z["pos"][e, s_, j, :2]; r_ = z["robot"][e, j, :2]; bf[i] = np.cos(bb[e, s_, j] - np.arctan2(r_[1] - p_[1], r_[0] - p_[0]))
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
from ours import labels as _lab, estimator as _est
V3 = _lab.rule_v3_veto(rule, pspd, cosv, dist, bf)
F = pd.DataFrame(index=range(N), columns=["pre_cpa", "act_min", "gain", "dev", "dmin_all"], dtype=float)
for i, q in enumerate(meta.itertuples()):
    g = G.get((q.clip, q.person))
    if g is None: continue
    t0 = np.load(Bp / f"v0_pilot/sns_all/features/{q.clip}.npz", allow_pickle=True)["bag_ns"].astype(np.int64)[0]; rec = int(q.recording)
    t = (g.t_ns.values - t0) * 1e-9; tg = np.arange(np.ceil(t[0] / 0.25) * 0.25, t[-1] + 1e-9, 0.25)
    if len(tg) < 6: continue
    j = np.searchsorted(t, tg).clip(1, len(t) - 1); gap = (t[j] - t[j - 1]) > 1.0
    P = np.stack([np.interp(tg, t, g.ox.values), np.interp(tg, t, g.oy.values)], 1); P[gap] = np.nan
    P = np.stack([pd.Series(P[:, d]).rolling(4, center=True, min_periods=3).mean().values for d in (0, 1)], 1)
    rx, ry, _ = mc.pose_at(rec, (t0 + tg * 1e9).astype(float)); R = np.stack([rx, ry], 1); D = np.linalg.norm(P - R, axis=1)
    F.loc[i, "dmin_all"] = np.nanmin(D) if np.isfinite(D).any() else np.nan
    at = lambda s: int(np.argmin(np.abs(tg - s)))
    i0, im = at(0.0), at(-1.5)
    if abs(tg[i0]) > 0.15 or abs(tg[im] + 1.5) > 0.15 or not (np.isfinite(P[i0, 0]) and np.isfinite(P[im, 0])): continue
    pv = (P[i0] - P[im]) / 1.5; rv = (R[i0] - R[im]) / 1.5; rel = P[i0] - R[i0]; relv = pv - rv
    tc = np.clip(-(rel @ relv) / (relv @ relv + 1e-9), 0, 5.0); F.loc[i, "pre_cpa"] = np.linalg.norm(rel + relv * tc)
    w = (tg >= 0) & (tg <= 5.0) & np.isfinite(D)
    if w.sum() >= 6: F.loc[i, "act_min"] = D[w].min(); F.loc[i, "gain"] = F.loc[i, "act_min"] - F.loc[i, "pre_cpa"]
    i2 = at(2.0)
    if abs(tg[i2] - 2.0) < 0.15 and np.isfinite(P[i2, 0]): F.loc[i, "dev"] = np.linalg.norm(P[i2] - (P[i0] + pv * 2.0))
F["avoid"] = y; F["v3"] = V3; F["clip_cpa"] = cpa; F["clip_dist"] = dist; F["face"] = bf; F.to_csv("reports/full_track_features.csv", index=False)
res = {}
def au(score, m, sign): return roc_auc_score(y[m], sign * score[m]) if y[m].sum() and (1 - y[m]).sum() else np.nan
print("feature (higher = avoid direction)          n  avoid | AUROC this feature | same people: rule-v3+veto call AUROC, clip CPA AUROC")
for f_, sign in (("pre_cpa", -1), ("act_min", -1), ("gain", 1), ("dev", 1), ("dmin_all", -1)):
    m = F[f_].notna().values; s = F[f_].values.astype(float)
    r_ = dict(n=int(m.sum()), avoid=int(y[m].sum()), auroc=au(s, m, sign), v3_auroc=au(V3.astype(float), m, 1), clipcpa_auroc=au(cpa, m, -1)); res[f_] = r_
    print(f"{f_:10s} ({'low' if sign < 0 else 'high'} = avoid)  {r_['n']:3d} {r_['avoid']:3d}  | {r_['auroc']:.3f} | {r_['v3_auroc']:.3f}, {r_['clipcpa_auroc']:.3f}")
json.dump(res, open("reports/full_track_features.json", "w"), indent=1, default=float)
