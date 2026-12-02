"""Step M6: per-row visual cues for matched STARS people, labels file and coverage report.

Reads person_matches.parquet (status verified / probable only get cues), and for each of the 20 episode rows takes the matched
camera track's observation nearest in time (<= 60 ms; camera frames are every third bag frame, 10 Hz). A row with no such
observation is present=False and every cue is missing. `cam_row` indexes camera_people.parquet / camera_pose.npz of the
recording, so keypoints are read from there instead of being copied. `source_obs` identifies the camera frame; several rows may
share one (rows are 3.8 Hz, frames 10 Hz, so this is rare) and that is never counted as extra independent observations.

cam_x_lidarcal / cam_y_lidarcal are the foot-point ground position in the robot frame at the camera frame time using the
lidar-fitted extrinsics (NaN when the box is cut off at the bottom); they are metric, unlike the PHALP-compatible model used to
match.

Outputs under datasets/scand_stars_aligned/v1_match/: person_frame_alignment.parquet, labels.jsonl; reports/match_report.md
Usage: python -m scand_hst.export_matches
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import match_core as mc
from .calib_k import backproject
from .stars_align_all import OUT

REP = Path(__file__).resolve().parents[3] / "scand-hst/reports"
CLASSES = ["avoid", "follow", "overtake", "yield", "not_consider"]
DT_MAX = 0.06
CUES = ["x0", "y0", "x1", "y1", "pose_detected", "head_valid", "head_ear_only_valid", "face_visible", "body_valid",
        "head_yaw_camera", "body_yaw_camera", "face_score"]


def main():
    m = pd.read_parquet(OUT / "person_matches.parquet")
    al = pd.read_parquet(OUT / "episode_alignment.parquet").set_index("episode")
    rows = []
    for rec, g in m[m.status.isin(["verified", "probable"])].groupby("recording"):
        cam = pd.read_parquet(mc.BULK / f"rec{rec}/camera_people.parquet").reset_index(names="cam_row")
        by = {k: v.sort_values("t_ns") for k, v in cam.groupby("track")}
        for r in g.itertuples():
            tq = np.array(json.loads(al.loc[r.episode].row_t_ns), np.int64)
            tr = by.get(int(r.camera_assigned))
            for i, t in enumerate(tq):
                row = {"episode": r.episode, "person": r.person, "split": r.split, "recording": rec, "row": i, "t_ns": int(t),
                       "match_status": r.status, "strong": bool(r.strong), "camera_track": int(r.camera_assigned), "present": False}
                if tr is not None:
                    j = int(np.argmin(np.abs(tr.t_ns.values - t)))
                    if abs(tr.t_ns.values[j] - t) <= DT_MAX * 1e9:
                        o = tr.iloc[j]
                        xy = (np.array(backproject(mc._lidar_cal(), np.array([o.foot_u]), np.array([o.foot_v]))).ravel()
                              if not o.truncated_bottom else np.full(2, np.nan))
                        row.update({"present": True, "cam_row": int(o.cam_row), "dt_s": float((o.t_ns - t) / 1e9),
                                    "cam_x_lidarcal": float(xy[0]), "cam_y_lidarcal": float(xy[1]),
                                    "source_obs": f"rec{rec}:cam:{int(o.img_msg)}", **{c: o[c] for c in CUES}})
                rows.append(row)
    pf = pd.DataFrame(rows)
    pf.to_parquet(OUT / "person_frame_alignment.parquet")

    with open(OUT / "labels.jsonl", "w") as f:
        for r in m.itertuples():
            f.write(json.dumps({"episode_id": r.episode, "person_id": r.person, "split": r.split, "recording": int(r.recording),
                                "stars_released_action": {"hard": r.label, "probs": json.loads(r.label_probs) if isinstance(r.label_probs, str) else None},
                                "match_status": r.status, "direction": "unresolved"}) + "\n")

    L = []
    L.append("# STARS person to SCAND track matching\n")
    L.append(f"{len(m):,} released person targets in {m.episode.nunique():,} episodes. Thresholds were frozen on SocialNav-SUB (`validate_sns`); no STARS label was used.\n")
    L.append("## Status by split\n\n" + m.groupby(["split", "status"]).size().unstack(fill_value=0).to_markdown() + "\n")
    L.append("## Status by released class (all splits)\n\n" + m.groupby(["status", "label"]).size().unstack(fill_value=0).reindex(columns=CLASSES, fill_value=0).to_markdown() + "\n")
    cls = m.groupby("label").status.value_counts().unstack(fill_value=0).reindex(index=CLASSES)
    cls["share_verified"] = (cls.get("verified", 0) / cls.sum(axis=1)).round(3)
    L.append("## Class support kept as verified\n\n" + cls.to_markdown() + "\n")
    L.append(f"## Strong flag\n\n{int(m.strong.fillna(False).sum()):,} verified people are also chosen independently by the image-space rule (SNS: 100% precise on 49 people).\n")
    v = pf[pf.match_status == "verified"]
    L.append("## Cue coverage on verified rows\n")
    L.append(f"{len(v):,} person-rows (20 per person). Camera track present in {v.present.mean():.1%}; of present rows: pose {v[v.present].pose_detected.astype(bool).mean():.1%}, "
             f"head with face {v[v.present].head_valid.astype(bool).mean():.1%}, body yaw {v[v.present].body_valid.astype(bool).mean():.1%}.\n")
    L.append("## Episodes\n\n" + al.status.value_counts().to_frame().to_markdown() + "\n")
    (REP / "match_report.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
