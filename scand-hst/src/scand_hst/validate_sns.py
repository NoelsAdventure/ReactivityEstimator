"""Step M4: freeze person-matching thresholds on SocialNav-SUB, where the person<->image link is independent evidence.

Each SNS person has released robot-frame positions at 10 frames and a released box in each frame. Truth for a person is the
camera track whose YOLO box overlaps the released box (IoU >= 0.4) in at least 3 frames. The matcher sees only the released
positions (the same kind of data STARS people carry) and must pick that track from all camera tracks of the recording.
No STARS label is used. Output: reports/match_validation_sns.json and a printed accuracy table.

Usage: python -m scand_hst.validate_sns
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import match_core as mc
from .align import SNS

AL = Path(__file__).resolve().parents[3] / "datasets/scand_stars_aligned/v0_pilot"
REP = Path(__file__).resolve().parents[3] / "scand-hst/reports"
IOU_MIN, MIN_TRUTH_FRAMES, DT_MAX = 0.4, 3, 0.06


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def bearing(rec, t_ns, ox, oy):
    x, y, a = mc.pose_at(rec, t_ns)
    return np.arctan2(oy - y, ox - x)


def truth_track(cam, z, p, bag_ns):
    votes = {}
    ct = cam.t_ns.values
    for f, t in enumerate(bag_ns):
        if not z["track_present"][p, f]:
            continue
        j = int(np.argmin(np.abs(ct - t)))
        if abs(ct[j] - t) > DT_MAX * 1e9:
            continue
        sub = cam[cam.t_ns == ct[j]]
        best = max(((iou(z["box"][p, f], [r.x0, r.y0, r.x1, r.y1]), r.track) for r in sub.itertuples()), default=(0, None))
        if best[0] >= IOU_MIN:
            votes[best[1]] = votes.get(best[1], 0) + 1
    if not votes:
        return None, 0
    k = max(votes, key=votes.get)
    return (int(k), votes[k]) if votes[k] >= MIN_TRUTH_FRAMES else (None, votes[k])


def main():
    out = []
    for rp in sorted((AL / "sns_all/rows").glob("*.parquet")):
        clip = rp.stem
        rec = int(clip.split("_")[0])
        rows = pd.read_parquet(rp)
        z = np.load(AL / "sns_all/features" / f"{clip}.npz")
        pids = [str(x) for x in z["person_ids"]]
        cam = pd.read_parquet(mc.BULK / f"rec{rec}/camera_people.parquet")
        cands = {"camera": {}, "lidar": {}}
        tq_of, info = {}, {}
        for p, pid in enumerate(pids):
            r = rows[(rows.person_id == pid) & rows.track_present].sort_values("frame_index")
            if len(r) < mc.MIN_ROWS:
                continue
            tq = r.bag_ns.values
            pq = mc.robot_to_odom(rec, tq, r[["robot_frame_x", "robot_frame_y"]].values)
            truth, nv = truth_track(cam, z, p, rows[rows.person_id == pid].sort_values("frame_index").bag_ns.values)
            tq_of[pid], info[pid] = tq, {"truth": truth, "truth_frames": nv, "n": len(r)}
            for kind in cands:
                cands[kind][pid] = mc.score(rec, kind, tq, pq)
        asg = {kind: mc.assign(cands[kind]) for kind in cands}
        for pid in tq_of:
            row = {"clip": clip, "person": pid, **info[pid]}
            for kind in cands:
                sc = cands[kind][pid]
                a = asg[kind][pid]
                row[f"{kind}_assigned"] = a
                row[f"{kind}_best"] = int(sc.track.iloc[0]) if len(sc) else None
                row[f"{kind}_margin"] = mc.margin(sc)
                if a is not None:
                    row[f"{kind}_cost"] = float(sc[sc.track == a].median_d.iloc[0])
            if row["camera_assigned"] is not None and row["lidar_assigned"] is not None:
                row["agree"], row["agree_n"] = mc.bearing_agree(rec, "camera", row["camera_assigned"], "lidar", row["lidar_assigned"], tq_of[pid])
            out.append(row)
    df = pd.DataFrame(out)
    df.to_json(REP / "match_validation_sns_rows.json", orient="records", indent=1)
    t = df[df.truth.notna()].copy()
    t["ok"] = t.camera_assigned == t.truth
    print(f"{len(df)} SNS persons; {len(t)} with an IoU-verified camera track")
    print("joint (Hungarian) camera assignment correct:", round(float(t.ok.mean()), 3), "| assigned at all:", round(float(t.camera_assigned.notna().mean()), 3))
    grid = []
    for D in (2.0, 3.0, 4.0):
        for M in (0.0, 0.3, 0.6):
            for A in (None, 0.5, 0.7):
                sel = df[df.camera_assigned.notna() & (df.camera_cost <= D) & (df.camera_margin >= M)]
                if A is not None:
                    sel = sel[sel.agree.fillna(0) >= A]
                ts = sel[sel.truth.notna()]
                grid.append({"D": D, "M": M, "agree_min": A, "accepted": len(sel), "accepted_with_truth": len(ts),
                             "precision": round(float((ts.camera_assigned == ts.truth).mean()), 3) if len(ts) else None,
                             "recall_of_truth": round(len(ts) / len(t), 3), "accepted_without_truth": int(len(sel) - len(ts))})
    print(pd.DataFrame(grid).to_string())
    json.dump({"n_persons": len(df), "n_truth": len(t), "joint_camera_correct": float(t.ok.mean()), "grid": grid}, open(REP / "match_validation_sns.json", "w"), indent=1)


if __name__ == "__main__":
    main()
