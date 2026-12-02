"""Skeleton + label overlay videos for the pilot windows (frames come from the feature store)."""

import json
from pathlib import Path

import cv2
import numpy as np

from .associate import AL, encode_video
from .extract_pose import EAR_L, EAR_R, MIN_EAR_VIS

WS = Path(__file__).resolve().parents[3]
LIMBS = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28)]


def render(name, frame_files, labels, status, out_mp4, fps_hold=0.0667):
    z = np.load(AL / "features" / f"{name}.npz")
    pids = [str(x) for x in z["person_ids"]]
    tmp = AL / "overlays" / f"{name}_skeleton"
    tmp.mkdir(parents=True, exist_ok=True)
    paths = []
    for f, rel in enumerate(frame_files):
        im = cv2.imread(str(WS / "datasets" / rel if rel.startswith("socialnav_sub") else AL / rel))
        for p, pid in enumerate(pids):
            if not z["track_present"][p, f]:
                continue
            b = z["box"][p, f].astype(int)
            col = (0, 220, 0) if status[pid] in ("candidate", "released_track_id") else (0, 165, 255)
            cv2.rectangle(im, (b[0], b[1]), (b[2], b[3]), col, 2)
            txt = f"p{pid} [{labels[pid]}] {status[pid]}"
            if z["head_valid"][p, f]:
                txt += f" head={z['head_yaw_camera'][p, f]:.2f}"
            elif z["body_valid"][p, f]:
                txt += f" body={z['body_yaw_camera'][p, f]:.2f}(no face)"
            cv2.putText(im, txt, (b[0], max(14, b[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
            if z["pose_detected"][p, f]:
                k = z["kp2d"][p, f]
                v = z["vis"][p, f]
                for a, c in LIMBS:
                    cv2.line(im, tuple(int(t) for t in k[a]), tuple(int(t) for t in k[c]), (255, 200, 0), 2)
                for i in range(33):
                    cv2.circle(im, tuple(int(t) for t in k[i]), 3, (0, 0, 255) if v[i] > MIN_EAR_VIS else (150, 150, 150), -1)
                for i in (EAR_L, EAR_R):
                    cv2.circle(im, tuple(int(t) for t in k[i]), 5, (255, 0, 0), 2)
        cv2.putText(im, f"{name} frame {f}", (10, im.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        q = tmp / f"{f:04d}.jpg"
        cv2.imwrite(str(q), im)
        paths.append(q)
    encode_video(paths, out_mp4, hold=fps_hold)
    return out_mp4
