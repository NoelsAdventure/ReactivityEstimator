"""Survey-labelled forecast windows for the ADE figure. Cohort survey people with a linked camera track (v1_stage2/timeline/obs.parquet: HMR2 ground
positions + 0.22 m, odom frame, ~10 Hz). One window per person: forecast time t_c = the time closest to the labelled clip's last frame such that
the track covers [t_c - 2 s, t_c + 3 s] with no gap > 1 s. History 7 samples at 3 Hz, future 9 samples (+1/3..+3 s), linear interpolation.
Label = the person's SURVEY label (judged on the clip; assumed to hold at t_c, which is within a few seconds of the clip).
Output v1_stage2/timeline/survey_ade_windows.npz. Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; python stage2/survey_ade_prep.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scand_hst import match_core as mc
D = (Path(__file__).resolve().parents[2] / "datasets/scand_stars_aligned/v1_stage2/timeline"); DT = 1 / 3
o = pd.read_parquet(D / "obs.parquet"); P = pd.read_csv(D / "people.csv"); o = o[o.src != "sns"]
H, F, Rr, meta = [], [], [], []
for (clip, person), g in o.groupby(["clip", "person"]):
    g = g.sort_values("t_ns"); t = g.t_ns.values.astype(float) / 1e9; xy = g[["ox", "oy"]].values
    pr = P[(P["clip"] == clip) & (P.person == person)].iloc[0]; t1 = pr["clip_t1"] / 1e9 if pr["clip_t1"] > 1e12 else pr["clip_t1"]
    cands = np.arange(t[0] + 2.0, t[-1] - 3.0 + 1e-9, 0.1)
    def ok(tc):
        s = (t >= tc - 2.0 - 0.15) & (t <= tc + 3.0 + 0.15); tt = t[s]
        return len(tt) > 5 and tt[0] <= tc - 2.0 + 0.15 and tt[-1] >= tc + 3.0 - 0.15 and np.diff(tt).max() <= 1.0
    cands = [c for c in cands if ok(c)]
    if not cands: continue
    tc = min(cands, key=lambda c: abs(c - t1))
    th = tc + np.arange(-6, 1) * DT; tf = tc + np.arange(1, 10) * DT; ta = np.r_[th, tf]
    pa = np.stack([np.interp(ta, t, xy[:, 0]), np.interp(ta, t, xy[:, 1])], -1)
    rx, ry, _ = mc.pose_at(int(pr["recording"]), ta * 1e9)
    H.append(pa[:7]); F.append(pa[7:]); Rr.append(np.stack([rx, ry], -1))
    meta.append(dict(clip=clip, person=int(person), recording=int(pr["recording"]), y=int(pr["person_action_label"] == 0), pa0=float(pr["pa0"]), tc_minus_clip_end=float(tc - t1), dist=float(np.hypot(*(pa[6] - [rx[6], ry[6]])))))
m = pd.DataFrame(meta); print("people", len(m), "avoid", int(m.y.sum()), "| |t_c - clip end| median s", float(m.tc_minus_clip_end.abs().median()), "dist median", float(m.dist.median()))
np.savez_compressed(D / "survey_ade_windows.npz", hist=np.array(H, np.float32), fut=np.array(F, np.float32), robot=np.array(Rr, np.float32)); m.to_csv(D / "survey_ade_windows.csv", index=False)
