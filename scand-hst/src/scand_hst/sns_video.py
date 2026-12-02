"""Visual cues for all 60 SocialNav-SUB clips plus one review video (released track IDs, boxes and human labels).

Per clip (10 bag frames): camera frame with released box, BlazePose skeleton, head (face seen) or body (no face) yaw
(camera frame only), released robot-frame positions top-down, and the human labels (robot->person / person->robot).
Outputs under datasets/scand_stars_aligned/v0_pilot/sns_all/ and reports/sns_all_clips.mp4.
Usage: python -m scand_hst.sns_video [--render-only | --no-render]   (--no-render: features only, no preview video; the video needs v0_pilot/labels.jsonl from `build --pilot`)
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .align import SNS
from .associate import AL, encode_video
from .extract_pose import MIN_EAR_VIS
from .features import sns_window
from .render import LIMBS

OUT = AL / "sns_all"
PAL = [(60, 200, 60), (60, 140, 255), (255, 120, 60), (220, 80, 220), (60, 220, 220), (200, 200, 60), (160, 160, 255), (120, 255, 160)]
W_BEV, W_CAM, H = 420, 960, 540


def labels_of(clip):
    out = {}
    for line in (AL / "labels.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["episode_id"] == clip and r["split"] == "sns_benchmark":
            out[r["person_id"]] = (r["robot_to_person_action"]["hard"], r["person_to_robot_action"]["hard"])
    return out




def bev(rows, pids, f, F):
    img = np.full((H, W_BEV, 3), 28, np.uint8)
    s, ox, oy = 28.0, W_BEV // 2, H - 40
    for r in (3, 6, 9, 12):
        cv2.circle(img, (ox, oy), int(r * s), (50, 50, 50), 1)
    cv2.fillPoly(img, [np.array([[ox, oy - 14], [ox - 8, oy + 8], [ox + 8, oy + 8]])], (255, 255, 255))
    for k in (-0.82, 0.82):
        cv2.line(img, (ox, oy), (int(ox - 14 * s * np.sin(k)), int(oy - 14 * s * np.cos(k))), (90, 90, 40), 1)
    for p, pid in enumerate(pids):
        col = PAL[p % len(PAL)]
        r = rows[(rows.person_id == pid) & (rows.frame_index <= f) & rows.expected_visible]
        pts = [(int(ox - y * s), int(oy - x * s)) for x, y in zip(r.robot_frame_x, r.robot_frame_y)]
        if len(pts) > 1:
            cv2.polylines(img, [np.array(pts)], False, col, 1)
        if pts and r.frame_index.iloc[-1] == f:
            cv2.circle(img, pts[-1], 7, col, -1)
            cv2.putText(img, f"p{pid}", (pts[-1][0] + 9, pts[-1][1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
    cv2.putText(img, "released SNS positions (robot frame)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return img


def render_clip(clip, tmp):
    z = np.load(OUT / "features" / f"{clip}.npz")
    pids = [str(x) for x in z["person_ids"]]
    rows = pd.read_parquet(OUT / "rows" / f"{clip}.parquet")
    lab = labels_of(clip)
    start = int(clip.split("_")[-1])
    files = sorted(rows.image_file.unique(), key=lambda s: int(Path(s).stem))
    paths = []
    for f, rel in enumerate(files):
        im = cv2.imread(str(SNS.parent.parent / rel))
        sc = W_CAM / im.shape[1]
        cam = cv2.resize(im, (W_CAM, int(im.shape[0] * sc)))
        for p, pid in enumerate(pids):
            if not z["track_present"][p, f]:
                continue
            col = PAL[p % len(PAL)]
            b = (z["box"][p, f] * sc).astype(int)
            cv2.rectangle(cam, (b[0], b[1]), (b[2], b[3]), col, 2)
            if z["head_valid"][p, f]:
                cue = f"head {np.degrees(z['head_yaw_camera'][p, f]):+.0f}"
            elif z["body_valid"][p, f]:
                cue = f"body {np.degrees(z['body_yaw_camera'][p, f]):+.0f} (no face)"
            else:
                cue = "no cue"
            cv2.putText(cam, f"p{pid} {cue}", (b[0], max(16, b[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
            if z["pose_detected"][p, f]:
                k = z["kp2d"][p, f] * sc
                for a, c in LIMBS:
                    cv2.line(cam, tuple(int(t) for t in k[a]), tuple(int(t) for t in k[c]), (255, 200, 0), 2)
                for i in range(33):
                    cv2.circle(cam, tuple(int(t) for t in k[i]), 3, (0, 0, 255) if z["vis"][p, f, i] > MIN_EAR_VIS else (150, 150, 150), -1)
        canvas = np.zeros((H + 150, W_BEV + W_CAM, 3), np.uint8)
        canvas[:H, :W_BEV] = bev(rows, pids, f, len(files))
        canvas[:cam.shape[0], W_BEV:] = cam
        y = H + 20
        cv2.putText(canvas, f"{clip}  frame {f + 1}/{len(files)}   (labels: robot->person / person->robot, majority of annotators)", (8, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        for p, pid in enumerate(pids):
            r2p, p2r = lab.get(pid, ("?", "?"))
            n = int(z["track_present"][p].sum())
            txt = f"p{pid}: {r2p} / {p2r}   track {n}/{len(files)}  pose {int(z['pose_detected'][p].sum())}  head {int(z['head_valid'][p].sum())}  body {int(z['body_valid'][p].sum())}"
            cv2.putText(canvas, txt, (8 + (p // 4) * 640, y + 26 + (p % 4) * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, PAL[p % len(PAL)], 1)
        q = tmp / f"{clip}_{f:02d}.jpg"
        cv2.imwrite(str(q), canvas)
        paths.append(q)
    return paths


def main(render_only=False, no_render=False):
    (OUT / "rows").mkdir(parents=True, exist_ok=True)
    clips = sorted(p.name for p in (SNS / "front_view").iterdir() if p.is_dir())
    if not render_only:
        for i, c in enumerate(clips):
            if not (OUT / "rows" / f"{c}.parquet").exists():
                pd.DataFrame(sns_window(c, OUT)).to_parquet(OUT / "rows" / f"{c}.parquet", index=False)
            print(i + 1, c, flush=True)
    if no_render:
        return
    tmp = AL / "overlays" / "sns_all"
    tmp.mkdir(parents=True, exist_ok=True)
    paths = []
    for c in clips:
        paths += render_clip(c, tmp)
    out = Path(__file__).resolve().parents[2] / "reports" / "sns_all_clips.mp4"
    encode_video(paths, out, hold=0.4)
    print("wrote", out, len(paths), "frames")


if __name__ == "__main__":
    main("--render-only" in sys.argv, "--no-render" in sys.argv)
