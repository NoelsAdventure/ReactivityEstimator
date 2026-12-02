"""Stage 1.3: BlazePose keypoints (33, HST order) for bbox crops of aligned camera frames.

Outputs per (frame, person): 2D keypoints in full-image pixels, hip-centred 3D keypoints (meters,
root-relative, NOT a metric global skeleton), per-joint visibility, validity masks and a
camera-frame head yaw derived from the ears (HST convention: keypoints 7/8). This is head-forward
direction from the skeleton, not eye gaze, and is not an independent modality.

Usage: python -m scand_hst.extract_pose smoke   # SNS 101_Spot_1_155 frame 155 + overlay
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

WS = Path(__file__).resolve().parents[3]
MODEL = WS / "scand-hst" / "models" / "pose_landmarker_heavy.task"
EXTRACTOR = "mediapipe-pose_landmarker_heavy-float16"
EAR_L, EAR_R = 7, 8  # BlazePose / HST indices (human_scene_transformer/jrdb/input_fn.py:31-35)
MIN_EAR_VIS = 0.5
FACE_MODEL = WS / "scand-hst" / "models" / "face_detection_yunet_2023mar.onnx"
FACE_SCORE_MIN = 0.6  # YuNet score on a head crop; BlazePose nose/eye visibility is ~1.0 even from behind
HEAD_CROP_PX = 192
SHOULDERS, HIPS = (11, 12), (23, 24)  # left, right
MIN_BODY_VIS = 0.5
PAD = 0.15


def make_landmarker():
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision

    opts = vision.PoseLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
    )
    return vision.PoseLandmarker.create_from_options(opts), mp


def crop_box(bbox, shape, pad=PAD):
    x0, y0, x1, y1 = bbox
    w, h = x1 - x0, y1 - y0
    x0, x1 = max(0, int(x0 - pad * w)), min(shape[1], int(x1 + pad * w))
    y0, y1 = max(0, int(y0 - pad * h)), min(shape[0], int(y1 + pad * h))
    return x0, y0, x1, y1


def head_yaw_camera(world, vis):
    """Yaw of the head-forward direction in the camera horizontal plane, from the ear vector.

    world: (33, 3) hip-centred coordinates. Returns (yaw_rad, valid). Only ears with
    visibility >= MIN_EAR_VIS count. The sign/axis convention is checked visually in the overlay
    review before this feeds any downstream stage.
    """
    if vis[EAR_L] < MIN_EAR_VIS or vis[EAR_R] < MIN_EAR_VIS:
        return float("nan"), False
    e = world[EAR_R] - world[EAR_L]
    return float(np.arctan2(e[2], e[0]) + np.pi / 2), True


_FACE = None


def face_score(image_bgr, bbox, kp2d):
    """YuNet face score on a head crop centred on the BlazePose nose/ears (0 if none). Evidence the face is toward
    the camera: BlazePose visibility cannot tell (it reports ~1.0 for nose/eyes of people seen from behind).
    Eyeball check on 42 random SNS head crops: ~90% agreement at 0.6; not a labelled benchmark."""
    global _FACE
    if _FACE is None:
        _FACE = cv2.FaceDetectorYN.create(str(FACE_MODEL), "", (HEAD_CROP_PX, HEAD_CROP_PX), 0.3, 0.3, 5000)
    k = kp2d[[0, 7, 8]]
    if np.isnan(k).all():
        return 0.0
    cx, cy = np.nanmean(k, 0)
    w = max(24.0, (bbox[2] - bbox[0]) * 0.6)
    x0, y0, x1, y1 = [int(v) for v in (cx - w / 2, cy - w / 2, cx + w / 2, cy + w / 2)]
    c = image_bgr[max(0, y0):y1, max(0, x0):x1]
    if c.size == 0:
        return 0.0
    c = cv2.resize(c, (HEAD_CROP_PX, HEAD_CROP_PX), interpolation=cv2.INTER_CUBIC)
    _FACE.setInputSize((HEAD_CROP_PX, HEAD_CROP_PX))
    _, f = _FACE.detect(c)
    return 0.0 if f is None else float(f[:, -1].max())


def body_yaw_camera(world, vis):
    """Torso yaw in the camera horizontal plane from the mean of the shoulder and hip left->right vectors.

    Skeleton-derived and camera-frame like the head yaw. For people seen from behind the left/right labels are
    model-guessed, so the front/back sign is less certain than for face-visible people.
    """
    idx = SHOULDERS + HIPS
    if any(vis[i] < MIN_BODY_VIS for i in idx):
        return float("nan"), False
    v = (world[SHOULDERS[1]] - world[SHOULDERS[0]]) + (world[HIPS[1]] - world[HIPS[0]])
    return float(np.arctan2(v[2], v[0]) + np.pi / 2), True


def extract(landmarker, mp, image_bgr, bbox):
    x0, y0, x1, y1 = crop_box(bbox, image_bgr.shape)
    crop = cv2.cvtColor(image_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
    res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop)))
    nan = np.full((33, 2), np.nan), np.full((33, 3), np.nan), np.zeros(33)
    if not res.pose_landmarks:
        return {"detected": False, "kp2d": nan[0], "kp3d": nan[1], "vis": nan[2],
                "head_yaw": float("nan"), "head_ear_only_valid": False, "face_score": float("nan"), "face_visible": False,
                "head_valid": False,
                "body_yaw": float("nan"), "body_valid": False, "crop": (x0, y0, x1, y1)}
    lm, wl = res.pose_landmarks[0], res.pose_world_landmarks[0]
    kp2d = np.array([[l.x * (x1 - x0) + x0, l.y * (y1 - y0) + y0] for l in lm])
    kp3d = np.array([[l.x, l.y, l.z] for l in wl])
    vis = np.array([l.visibility for l in lm])
    yaw, ears_ok = head_yaw_camera(kp3d, vis)
    fs = face_score(image_bgr, bbox, kp2d)
    fv = fs >= FACE_SCORE_MIN
    byaw, bok = body_yaw_camera(kp3d, vis)
    return {"detected": True, "kp2d": kp2d, "kp3d": kp3d, "vis": vis,
            "head_yaw": yaw, "head_ear_only_valid": ears_ok, "face_score": fs, "face_visible": fv, "head_valid": ears_ok and fv,
            "body_yaw": byaw, "body_valid": bok, "crop": (x0, y0, x1, y1)}


def draw(image, bbox, r, label):
    out = image.copy()
    cv2.rectangle(out, tuple(int(v) for v in bbox[:2]), tuple(int(v) for v in bbox[2:]), (0, 200, 0), 2)
    if r["detected"]:
        for (x, y), v in zip(r["kp2d"], r["vis"]):
            cv2.circle(out, (int(x), int(y)), 3, (0, 0, 255) if v > MIN_EAR_VIS else (150, 150, 150), -1)
        for i in (EAR_L, EAR_R):
            cv2.circle(out, tuple(int(v) for v in r["kp2d"][i]), 5, (255, 0, 0), 2)
    txt = f"{label} yaw={'%.2f' % r['head_yaw'] if r['head_valid'] else 'n/a'}"
    cv2.putText(out, txt, (int(bbox[0]), max(15, int(bbox[1]) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return out


def smoke():
    clip, frame = "101_Spot_1_155", 155
    sns = WS / "datasets" / "socialnav_sub" / "data"
    img = cv2.imread(str(sns / "front_view" / clip / f"{frame}.jpg"))
    coords = json.loads((sns / "prompts" / clip / f"{clip}_localized_obj_coords.json").read_text())
    lab = coords["tracking_id_to_annotated_label_id"]
    lm, mp = make_landmarker()
    vis_img, rows = img, []
    for tid, tr in coords["track_id_to_object_trajectory"].items():
        if tid not in lab:
            continue
        at = [s for s in tr if s["timestep"] == 0]
        if not at:
            continue
        r = extract(lm, mp, img, at[0]["bbox"])
        rows.append((tid, lab[tid], r["detected"], r["head_valid"], float(np.nanmean(r["vis"]))))
        vis_img = draw(vis_img, at[0]["bbox"], r, f"p{lab[tid]} id{tid}")
    out = WS / "scand-hst" / "reports" / "smoke_pose_101_155_f155.jpg"
    cv2.imwrite(str(out), vis_img)
    for row in rows:
        print("track %s p%s detected=%s head_valid=%s mean_vis=%.2f" % row)
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["smoke"])
    ap.parse_args()
    smoke()
