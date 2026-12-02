"""Step 2: sliding survey-format windows over each cohort clip. Window end t_end every 0.2569 s; 10 raw steps at t_end-(9-j)*0.2569 s; person position = linear interpolation of the observed track (none outside the track or across a gap > 1 s);
robot = odom at the same times; everything re-expressed in the robot frame of the window's first step; then the validated survey path (interp_pose 10->20 rows, fill_raw = gaps interpolated/ends held, >= 3 observed raw steps).
One episode per (clip, t_end) holding every cohort person of the clip that has >= 3 observed steps. Output v1_stage2/stage2a/timeline_filled/{sns_test_v1.npz, windows.csv} (windows.csv row order = embedding order). Usage: python stage2/timeline_windows.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scand_hst import match_core as mc
from common import WS, T
from sns_native_all import interp_pose, fill_raw

B = WS / "datasets/scand_stars_aligned"; TL = B / "v1_stage2/timeline"; import os
DT = float(os.environ.get("TL_DT", 0.2569)); END_ONLY = bool(os.environ.get("TL_END_ONLY")); OUTN = os.environ.get("TL_OUT", "timeline_filled"); DTN = int(round(DT * 1e9)); MIN_STEPS = 3; MAXGAP = 1.0e9; P = 21


def heading(xy):
    th = np.zeros(len(xy)); last = 0.0
    for k in range(len(xy)):
        a, b = max(0, k - 2), min(len(xy) - 1, k + 2); d = xy[b] - xy[a]
        if np.linalg.norm(d) >= 0.1: last = np.arctan2(d[1], d[0])
        th[k] = last
    return th


def sample(o, ts):
    """o: sorted obs (t_ns, ox, oy); ts: query times -> [n,2] odom positions, NaN outside track or across a gap > 1 s."""
    out = np.full((len(ts), 2), np.nan); t = o.t_ns.values
    for k, q in enumerate(ts):
        j = np.searchsorted(t, q)
        if j < len(t) and t[j] == q: out[k] = [o.ox.values[j], o.oy.values[j]]; continue
        if j == 0 or j == len(t) or t[j] - t[j - 1] > MAXGAP: continue
        w = (q - t[j - 1]) / (t[j] - t[j - 1]); out[k] = [(1 - w) * o.ox.values[j - 1] + w * o.ox.values[j], (1 - w) * o.oy.values[j - 1] + w * o.oy.values[j]]
    return out


def main():
    obs = pd.read_parquet(TL / "obs.parquet"); pp = pd.read_csv(TL / "people.csv"); rob, pos, pvs, pv, rows, eps = [], [], [], [], [], []
    for clip, g in pp.groupby("clip"):
        rec = int(clip.split("_")[0]); tracks = {int(p): obs[(obs["clip"] == clip) & (obs.person == p)].sort_values("t_ns") for p in g.person}
        lo = min(o.t_ns.min() for o in tracks.values()); hi = max(o.t_ns.max() for o in tracks.values()); persons = sorted(tracks)
        for t_end in ([np.int64(g.clip_t1.iloc[0])] if END_ONLY else np.arange(lo, hi + 1, DTN, dtype=np.int64)):
            ts = t_end - (9 - np.arange(10)) * DTN; x_, y_, a_ = mc.pose_at(rec, ts.astype(float)); c0, s0 = np.cos(a_[0]), np.sin(a_[0])
            ra = np.stack([c0 * (x_ - x_[0]) + s0 * (y_ - y_[0]), -s0 * (x_ - x_[0]) + c0 * (y_ - y_[0]), np.arctan2(np.sin(a_ - a_[0]), np.cos(a_ - a_[0]))], 1).astype(np.float32); slots = []
            for p in persons:
                xy = sample(tracks[p], ts); ok = np.isfinite(xy[:, 0])
                if ok.sum() < MIN_STEPS: continue
                o = xy - [x_[0], y_[0]]; rel = np.stack([c0 * o[:, 0] + s0 * o[:, 1], -s0 * o[:, 0] + c0 * o[:, 1]], 1)
                f = np.stack([np.interp(np.arange(10), np.where(ok)[0], rel[ok, d]) for d in (0, 1)], 1); hd = heading(f); a = np.concatenate([f, hd[:, None]], 1).astype(np.float32); a[~ok] = np.nan
                af, _ = interp_pose(fill_raw(a)); slots.append((p, af, int(ok.sum())))
            if not slots: continue
            e = len(rob); r_, _ = interp_pose(ra); rob.append(r_); P_ = np.full((P, T, 3), np.nan, np.float32); V = np.zeros(P, bool)
            for k, (p, af, n) in enumerate(slots): P_[k] = af; V[k] = True; rows.append(dict(episode=e, slot=k, clip=clip, person=p, t_end_ns=int(t_end), t_rel_s=(t_end - lo) / 1e9, n_obs=n))
            pos.append(P_); pv.append(V)
    E = len(rob); pos = np.stack(pos); pv = np.stack(pv); O = B / "v1_stage2/stage2a" / OUTN; O.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(O / "sns_test_v1.npz", robot=np.nan_to_num(np.stack(rob)).astype(np.float32), pos=pos, person_valid=pv, pos_valid=np.repeat(pv[:, :, None], T, 2), t_s=np.tile(np.linspace(0, 9 * DT, T, dtype=np.float32), (E, 1)), episode=np.array([f"w{i}" for i in range(E)]))
    w = pd.DataFrame(rows); w.to_csv(O / "windows.csv", index=False); w.to_csv(O / "people.csv", index=False)
    print("episodes", E, "person-windows", len(w), "| people", w.groupby(["clip", "person"]).ngroups, "| n_obs", w.n_obs.value_counts().sort_index().to_dict())


if __name__ == "__main__": main()
