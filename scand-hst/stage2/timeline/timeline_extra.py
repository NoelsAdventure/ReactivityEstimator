"""Unlabelled people for the timeline video: every OTHER v1 ByteTrack camera track in the cohort clips' time range (not a labelled survey person), positioned with the same ViTDet-H+HMR2 +0.22 m rule as timeline_link.py
(IoU >= 0.5 on the same image, bottom-truncated boxes and > 30 m dropped), at least MIN_OBS accepted observations. Their windows are scored in SEPARATE episodes (only unlabelled people of the clip, at most 20 nearest) so the labelled people's scores stay exactly as before.
Output v1_stage2/timeline/obs_extra.parquet, v1_stage2/stage2a/timeline_extra/{sns_test_v1.npz, windows.csv}. Usage: python stage2/timeline/timeline_extra.py (venv scand-hst, PYTHONPATH=src)"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(_SELF.parents[1])); sys.path.insert(0, str(_SELF.parents[2] / "src"))
from scand_hst import match_core as mc
from common import WS, T
from sns_native_all import interp_pose, fill_raw
from timeline_link import iou, FWD, MAX_RANGE, IOU
import timeline_windows as TW

B = WS / "datasets/scand_stars_aligned"; D = B / "v1_stage2"; MIN_OBS = 8; MAXP = 20


def main():
    pp = pd.read_csv(D / "timeline/people.csv"); s = pd.read_csv(D / "stage2a/timeline_filled/scores.csv"); lk = pd.read_csv(B / "v1_stage2b/stage2b/sns_box_link.csv"); rows = []; info = []; v1c = {}; v2c = {}
    for clip, g in pp.groupby("clip"):
        rec = int(clip.split("_")[0]); ts = s[s["clip"] == clip].t_end_ns; lo, hi = int(ts.min()) - 10 * TW.DTN, int(ts.max())
        if rec not in v1c: v1c[rec] = pd.read_parquet(mc.BULK / f"rec{rec}/camera_people.parquet"); v2c[rec] = pd.read_parquet(B / f"v2_best/rec{rec}/camera_people_best.parquet")
        used = set(lk[lk["clip"] == clip].truth.dropna().astype(int)); v1 = v1c[rec]; v1 = v1[(v1.t_ns >= lo) & (v1.t_ns <= hi) & ~v1.track.isin(used)]; v2 = v2c[rec]; v2 = v2[(v2.t_ns >= lo) & (v2.t_ns <= hi)]; v2g = {t: d for t, d in v2.groupby("t_ns")}
        for tid, tr in v1.groupby("track"):
            out = []
            for o in tr.sort_values("t_ns").itertuples():
                if o.truncated_bottom or o.t_ns not in v2g: continue
                cand = v2g[o.t_ns]; ii = iou(np.array([o.x0, o.y0, o.x1, o.y1]), cand[["x0", "y0", "x1", "y1"]].values); j = int(np.argmax(ii))
                if ii[j] < IOU: continue
                r = cand.iloc[j]; fx, fy = r.rx + FWD, r.ry
                if np.hypot(fx, fy) > MAX_RANGE: continue
                out.append((o.t_ns, r.rob_x + np.cos(r.rob_a) * fx - np.sin(r.rob_a) * fy, r.rob_y + np.sin(r.rob_a) * fx + np.cos(r.rob_a) * fy))
            if len(out) >= MIN_OBS: d = pd.DataFrame(out, columns=["t_ns", "ox", "oy"]); d["clip"] = clip; d["person"] = 1000 + int(tid); rows.append(d)
    obs = pd.concat(rows, ignore_index=True); obs.to_parquet(D / "timeline/obs_extra.parquet"); print("unlabelled tracks", obs.groupby(["clip", "person"]).ngroups, "in", obs["clip"].nunique(), "clips")
    rob, pos, pv, wr = [], [], [], []
    for clip, g in obs.groupby("clip"):
        rec = int(clip.split("_")[0]); ts = s[s["clip"] == clip].t_end_ns.values; tracks = {p: d.sort_values("t_ns") for p, d in g.groupby("person")}
        for t_end in np.unique(ts):
            t_end = int(t_end); tt = t_end - (9 - np.arange(10)) * TW.DTN; x_, y_, a_ = mc.pose_at(rec, tt.astype(float)); c0, s0 = np.cos(a_[0]), np.sin(a_[0])
            ra = np.stack([c0 * (x_ - x_[0]) + s0 * (y_ - y_[0]), -s0 * (x_ - x_[0]) + c0 * (y_ - y_[0]), np.arctan2(np.sin(a_ - a_[0]), np.cos(a_ - a_[0]))], 1).astype(np.float32); sl = []
            for p, o in tracks.items():
                xy = TW.sample(o, tt); ok = np.isfinite(xy[:, 0])
                if ok.sum() < TW.MIN_STEPS: continue
                rel = np.stack([c0 * (xy[:, 0] - x_[0]) + s0 * (xy[:, 1] - y_[0]), -s0 * (xy[:, 0] - x_[0]) + c0 * (xy[:, 1] - y_[0])], 1)
                f = np.stack([np.interp(np.arange(10), np.where(ok)[0], rel[ok, d]) for d in (0, 1)], 1); a = np.concatenate([f, TW.heading(f)[:, None]], 1).astype(np.float32); a[~ok] = np.nan; af, _ = interp_pose(fill_raw(a))
                sl.append((float(np.hypot(*(af[-1, :2] - ra[-1, :2]))), p, af, int(ok.sum())))
            if not sl: continue
            sl = sorted(sl, key=lambda q: q[0])[:MAXP]; e = len(rob); r_, _ = interp_pose(ra); rob.append(r_); P_ = np.full((TW.P, T, 3), np.nan, np.float32); V = np.zeros(TW.P, bool)
            for k, (_, p, af, n) in enumerate(sl): P_[k] = af; V[k] = True; wr.append(dict(episode=e, slot=k, clip=clip, person=p, t_end_ns=t_end, n_obs=n))
            pos.append(P_); pv.append(V)
    E = len(rob); O = D / "stage2a/timeline_extra"; O.mkdir(exist_ok=True, parents=True); pos = np.stack(pos); pv = np.stack(pv)
    np.savez_compressed(O / "sns_test_v1.npz", robot=np.nan_to_num(np.stack(rob)).astype(np.float32), pos=pos, person_valid=pv, pos_valid=np.repeat(pv[:, :, None], T, 2), t_s=np.tile(np.linspace(0, 9 * TW.DT, T, dtype=np.float32), (E, 1)), episode=np.array([f"x{i}" for i in range(E)]))
    w = pd.DataFrame(wr); w.to_csv(O / "windows.csv", index=False); w.to_csv(O / "people.csv", index=False); print("episodes", E, "person-windows", len(w), "people", w.groupby(["clip", "person"]).ngroups)


if __name__ == "__main__": main()
