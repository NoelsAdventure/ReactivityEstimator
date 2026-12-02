"""Stage 1.3/1.4: per-person, per-frame visual features and person_frame_alignment rows for pilot windows.

Feature file <out>/features/<episode>.npz (all arrays indexed [person, frame, ...]; missing = NaN AND mask False,
so a valid zero is never confused with missing):
  kp2d (P,F,33,2) px; kp3d (P,F,33,3) BlazePose hip-centred metres (root-relative, not metric global);
  vis (P,F,33); box (P,F,4); box_conf (P,F); track_present, pose_detected, head_valid (P,F) bool;
  head_yaw_camera (P,F) rad; bag_ns (F,) int64; person_ids (P,); extractor / head_frame strings.
Head yaw is camera-horizontal-plane yaw from the ear vector (HST keypoints 7/8); no camera extrinsics exist
in the bags, so there is NO robot-frame head yaw. It is not eye gaze and not an independent modality.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .align import SNS, load_ns
from .extract_pose import EXTRACTOR, extract, make_landmarker
from .associate import AL, IMG_H

WS = Path(__file__).resolve().parents[3]
HEAD_FRAME = ("camera horizontal plane (ear-vector perpendicular); head_valid = ears AND YuNet face score >= 0.6; "
              "body yaw from shoulders+hips; sign convention checked visually on one SNS frame only")


def _empty(P, F):
    return {
        "kp2d": np.full((P, F, 33, 2), np.nan, np.float32), "kp3d": np.full((P, F, 33, 3), np.nan, np.float32),
        "vis": np.zeros((P, F, 33), np.float32), "box": np.full((P, F, 4), np.nan, np.float32),
        "box_conf": np.full((P, F), np.nan, np.float32), "track_present": np.zeros((P, F), bool),
        "pose_detected": np.zeros((P, F), bool), "head_valid": np.zeros((P, F), bool),
        "head_yaw_camera": np.full((P, F), np.nan, np.float32),
        "head_ear_only_valid": np.zeros((P, F), bool), "face_visible": np.zeros((P, F), bool),
        "face_score": np.full((P, F), np.nan, np.float32),
        "body_yaw_camera": np.full((P, F), np.nan, np.float32), "body_valid": np.zeros((P, F), bool),
    }


def _fill(a, p, f, box, conf, r):
    a["box"][p, f] = box
    a["box_conf"][p, f] = conf
    a["track_present"][p, f] = True
    a["pose_detected"][p, f] = r["detected"]
    if r["detected"]:
        a["kp2d"][p, f], a["kp3d"][p, f], a["vis"][p, f] = r["kp2d"], r["kp3d"], r["vis"]
    a["head_valid"][p, f] = r["head_valid"]
    a["head_ear_only_valid"][p, f] = r["head_ear_only_valid"]
    a["face_visible"][p, f] = r["face_visible"]
    a["face_score"][p, f] = r["face_score"]
    a["body_valid"][p, f] = r["body_valid"]
    if r["head_valid"]:
        a["head_yaw_camera"][p, f] = r["head_yaw"]
    if r["body_valid"]:
        a["body_yaw_camera"][p, f] = r["body_yaw"]


def stars_window(assoc_path, out_dir):
    """Features for the people with an assigned track in an association json."""
    A = json.loads(Path(assoc_path).read_text())
    lm, mp = make_landmarker()
    pids = sorted(A["persons"], key=int)
    F = len(A["frames"])
    a = _empty(len(pids), F)
    rows = []
    for p, pid in enumerate(pids):
        info = A["persons"][pid]
        trk = info.get("track")
        for f, fr in enumerate(A["frames"]):
            pf = fr["persons"][pid]
            det = next((d for d in fr["detections"] if trk is not None and d["track"] == trk), None)
            if det is not None:
                img = cv2.imread(str(AL / fr["file"]))
                _fill(a, p, f, det["box"], det["conf"], extract(lm, mp, img, det["box"]))
            rows.append({
                "episode_id": A["episode"], "person_id": pid, "frame_index": f, "bag_ns": fr["bag_ns"],
                "image_file": fr["file"], "position_provenance": "interpolated linearly between released rows",
                "robot_frame_x": pf["x"], "robot_frame_y": pf["y"], "expected_visible": pf["expected_visible"],
                "pred_u": pf["uv"][0] if pf["uv"] else np.nan, "pred_v": pf["uv"][1] if pf["uv"] else np.nan,
                "association_status": info["status"], "assigned_track": trk,
                "review_status": "pending_user_review",
                "track_present": det is not None,
                "pose_detected": bool(a["pose_detected"][p, f]), "head_valid": bool(a["head_valid"][p, f]),
                "head_ear_only_valid": bool(a["head_ear_only_valid"][p, f]), "body_valid": bool(a["body_valid"][p, f]),
            })
    _save(out_dir, A["episode"], a, [fr["bag_ns"] for fr in A["frames"]], pids)
    return rows


def sns_window(clip, out_dir):
    """Features from the released JPEGs and boxes of one SNS clip (bag frame times via exact odom alignment)."""
    from .align import align_sns_clip

    al = align_sns_clip(clip)
    _, image_ns = load_ns(al["recording"])
    coords = json.loads((SNS / "prompts" / clip / f"{clip}_localized_obj_coords.json").read_text())
    lab = coords["tracking_id_to_annotated_label_id"]
    start = int(clip.split("_")[-1])
    frames = sorted(al["clip_frames"])
    pids = [str(v) for _, v in sorted(lab.items(), key=lambda kv: kv[1])]
    tid_of = {str(v): k for k, v in lab.items()}
    lm, mp = make_landmarker()
    a = _empty(len(pids), len(frames))
    rows = []
    for p, pid in enumerate(pids):
        tr = {s["timestep"]: s for s in coords["track_id_to_object_trajectory"][tid_of[pid]]}
        for f, fidx in enumerate(frames):
            s = tr.get(fidx - start)
            if s is not None:
                img = cv2.imread(str(SNS / "front_view" / clip / f"{fidx}.jpg"))
                _fill(a, p, f, s["bbox"], np.nan, extract(lm, mp, img, s["bbox"]))
            rows.append({
                "episode_id": clip, "person_id": pid, "frame_index": f,
                "bag_ns": int(image_ns[al["clip_image_idx"][fidx]]),
                "image_file": f"socialnav_sub/data/front_view/{clip}/{fidx}.jpg",
                "position_provenance": "released SNS robot-frame position" if s else "no released track at this frame",
                "robot_frame_x": float(s["center_x"]) if s else np.nan, "robot_frame_y": float(s["center_y"]) if s else np.nan,
                "expected_visible": s is not None, "pred_u": np.nan, "pred_v": np.nan,
                "association_status": "released_track_id", "assigned_track": int(tid_of[pid]),
                "review_status": "not_applicable_released_ids",
                "track_present": s is not None,
                "pose_detected": bool(a["pose_detected"][p, f]), "head_valid": bool(a["head_valid"][p, f]),
                "head_ear_only_valid": bool(a["head_ear_only_valid"][p, f]), "body_valid": bool(a["body_valid"][p, f]),
            })
    _save(out_dir, clip, a, [r["bag_ns"] for r in rows if r["person_id"] == pids[0]], pids)
    return rows


def _save(out_dir, name, a, bag_ns, pids):
    d = Path(out_dir) / "features"
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{name}.npz", **a, bag_ns=np.array(bag_ns, np.int64), person_ids=np.array(pids),
                        extractor=EXTRACTOR, head_frame=HEAD_FRAME)


def write_alignment(rows, out):
    df = pd.DataFrame(rows).sort_values(["episode_id", "person_id", "frame_index"], key=lambda c: c.astype(str).str.zfill(8) if c.name == "person_id" else c)
    df.to_parquet(Path(out) / "person_frame_alignment.parquet", index=False)
    return df


def coverage(df):
    """Coverage over expected-visible person-frames, by window/person and by distance bin."""
    exp = df[df.expected_visible]
    g = exp.groupby(["episode_id", "person_id"]).agg(
        n_expected=("frame_index", "size"), track=("track_present", "sum"),
        pose=("pose_detected", "sum"), head_ear_only=("head_ear_only_valid", "sum"),
        head=("head_valid", "sum"), body=("body_valid", "sum")).reset_index()
    bins = pd.cut(exp.robot_frame_x, [0, 3, 6, 10, 30])
    byd = exp.groupby(bins, observed=True).agg(n=("frame_index", "size"), track=("track_present", "mean"),
                                               pose=("pose_detected", "mean"), head=("head_valid", "mean"),
                                               body=("body_valid", "mean")).reset_index()
    return g, byd
