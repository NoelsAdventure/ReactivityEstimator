"""Step 1 of the timeline view: follow every cohort survey person for as long as the camera saw them.
Cohort = every clip with at least one person-action 'avoid' person, with all its labelled people. Identity: the v1 ByteTrack id of `sns_box_link.csv` (column truth). Position: the v2_best ViTDet-H+HMR2 box on the SAME image
(same t_ns, best IoU >= 0.5), pelvis ground position (rx, ry in the robot frame of that image) + 0.22 m forward (the constant HMR2 offset against VoxelNeXt), converted to the odom frame. Rejected: v1 boxes cut off at the image
bottom, positions beyond 30 m. People without a verified track keep only their 10 released survey positions (flag src='sns').
Output: v1_stage2/timeline/obs.parquet (clip, person, t_ns, ox, oy, src) and people.csv (cohort table + seconds seen). Usage: python stage2/timeline_link.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scand_hst import match_core as mc
from common import WS

B = WS / "datasets/scand_stars_aligned"; OUTD = B / "v1_stage2/timeline"; OUTD.mkdir(exist_ok=True, parents=True)
FWD = 0.22; MAX_RANGE = 30.0; IOU = 0.5


def iou(a, b):
    ix = np.clip(np.minimum(a[2], b[:, 2]) - np.maximum(a[0], b[:, 0]), 0, None); iy = np.clip(np.minimum(a[3], b[:, 3]) - np.maximum(a[1], b[:, 1]), 0, None); i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - i)


def main():
    from sns_verify_eval import clip_arrays
    m = pd.read_csv(B / "v1_stage2/stage2a/sns_native_all/people.csv"); keep = m.groupby("clip").person_action_label.apply(lambda s: (s == 0).any()); m = m[m["clip"].isin(keep[keep].index)].copy()
    lk = pd.read_csv(B / "v1_stage2b/stage2b/sns_box_link.csv")[["clip", "person", "truth"]]; m = m.merge(lk, on=["clip", "person"], how="left")
    obs = []; stat = []; v1c = {}; v2c = {}
    for q in m.itertuples():
        feats = np.load(B / f"v0_pilot/sns_all/features/{q.clip}.npz", allow_pickle=True)["bag_ns"].astype(np.int64); rec = int(q.recording)
        robot, people = clip_arrays(q.clip); raw = people[q.person]; ok = np.isfinite(raw).all(1)
        x0, y0, a0 = mc.pose_at(rec, float(feats[0])); c, s = np.cos(a0), np.sin(a0)
        sx = x0 + c * raw[ok, 0] - s * raw[ok, 1]; sy = y0 + s * raw[ok, 0] + c * raw[ok, 1]
        n_link = 0
        if np.isfinite(q.truth):
            if rec not in v1c: v1c[rec] = pd.read_parquet(mc.BULK / f"rec{rec}/camera_people.parquet"); v2c[rec] = pd.read_parquet(B / f"v2_best/rec{rec}/camera_people_best.parquet")
            tr = v1c[rec][v1c[rec].track == int(q.truth)].sort_values("t_ns"); v2 = v2c[rec]; rows = []
            for o in tr.itertuples():
                if o.truncated_bottom: continue
                cand = v2[v2.t_ns == o.t_ns]
                if len(cand) == 0: continue
                ii = iou(np.array([o.x0, o.y0, o.x1, o.y1]), cand[["x0", "y0", "x1", "y1"]].values); j = int(np.argmax(ii))
                if ii[j] < IOU: continue
                r = cand.iloc[j]; fx, fy = r.rx + FWD, r.ry
                if np.hypot(fx, fy) > MAX_RANGE: continue
                rows.append((o.t_ns, r.rob_x + np.cos(r.rob_a) * fx - np.sin(r.rob_a) * fy, r.rob_y + np.sin(r.rob_a) * fx + np.cos(r.rob_a) * fy, np.hypot(fx, fy)))
            n_link = len(rows)
            if n_link >= 3:
                d = pd.DataFrame(rows, columns=["t_ns", "ox", "oy", "rng"]); d["clip"] = q.clip; d["person"] = q.person; d["src"] = "hmr2"; obs.append(d)
        if n_link < 3:
            obs.append(pd.DataFrame({"t_ns": feats[ok], "ox": sx, "oy": sy, "rng": np.nan, "clip": q.clip, "person": q.person, "src": "sns"}))
        stat.append(dict(clip=q.clip, person=q.person, src="hmr2" if n_link >= 3 else "sns", n_obs=n_link if n_link >= 3 else int(ok.sum()), has_track=bool(np.isfinite(q.truth))))
    obs = pd.concat(obs, ignore_index=True); obs.to_parquet(OUTD / "obs.parquet")
    st = pd.DataFrame(stat); m = m.merge(st, on=["clip", "person"]); ts = np.array([np.load(B / f"v0_pilot/sns_all/features/{c}.npz", allow_pickle=True)["bag_ns"].astype(np.int64)[[0, 9]] for c in m["clip"]])
    g = obs.groupby(["clip", "person"]).t_ns.agg(["min", "max"]).reset_index(); m = m.merge(g, on=["clip", "person"]); m["clip_t0"] = ts[:, 0]; m["clip_t1"] = ts[:, 1]
    m["before_s"] = np.where(m.src == "hmr2", (m.clip_t0 - m["min"]) / 1e9, 0.0).clip(min=0); m["after_s"] = np.where(m.src == "hmr2", (m["max"] - m.clip_t1) / 1e9, 0.0).clip(min=0)
    m.to_csv(OUTD / "people.csv", index=False)
    print("cohort people", len(m), "clips", m["clip"].nunique(), "| avoid", int((m.person_action_label == 0).sum()), "| hmr2-linked", int((m.src == "hmr2").sum()), "sns-only", int((m.src == "sns").sum()))
    h = m[m.src == "hmr2"]; print("seen before clip s (median/p90):", h.before_s.median().round(2), h.before_s.quantile(.9).round(2), "| after:", h.after_s.median().round(2), h.after_s.quantile(.9).round(2))


if __name__ == "__main__": main()
