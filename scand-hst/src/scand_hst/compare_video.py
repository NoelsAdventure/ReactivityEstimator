"""Side-by-side review video for a STARS pilot window: released STARS data (top-down) vs the matched SCAND frames.

Left: robot path and people paths exactly as released (episode-start robot frame), moved to the frame's bag time by linear
interpolation between the 20 released rows. Right: the matched bag frame with the associated track box, BlazePose skeleton,
head/body cue text, and the released position projected through the ESTIMATED camera model (cross = where STARS says the
person should be). Bottom: per-person cue availability over time. Nothing here is a new label; associations are unreviewed.

Usage: python -m scand_hst.compare_video 67_Spot_0_200
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from .align import align_stars_episode
from .associate import AL, STARS, encode_video
from .render import LIMBS
from .extract_pose import MIN_EAR_VIS

COL = {"78": (60, 200, 60), "80": (60, 140, 255)}
W_BEV, H_TOP, W_CAM, H_STRIP = 640, 540, 960, 190
RANGE = 9.0  # metres shown each side of the robot path


def _interp(t, ts, rows):
    return [float(np.interp(t, ts, rows[:, i])) for i in range(rows.shape[1])]


def bev_xy(x, y, ox, oy, s):
    """Robot frame (x forward, y left) -> pixel, x up, y left."""
    return int(ox - y * s), int(oy - x * s)


def draw_bev(ep, ts, t, labels, status):
    img = np.full((H_TOP, W_BEV, 3), 28, np.uint8)
    rob = np.array(ep["robot_trajectory"])[:, 1:]
    s = (W_BEV / 2 - 30) / RANGE
    ox, oy = W_BEV // 2, H_TOP - 40
    for r in range(0, int(RANGE) + 1, 3):
        cv2.circle(img, (ox, oy), int(r * s), (50, 50, 50), 1)
    cv2.line(img, (ox, 0), (ox, H_TOP), (45, 45, 45), 1)
    pts = [bev_xy(x, y, ox, oy, s) for x, y, _ in rob]
    cv2.polylines(img, [np.array(pts)], False, (170, 170, 170), 1)
    k = int(np.searchsorted(ts, t, side="right"))
    if k > 1:
        cv2.polylines(img, [np.array(pts[:k])], False, (255, 255, 255), 2)
    rx, ry, rth = _interp(t, ts, rob)
    # episode-start frame: robot moves; draw the robot as a triangle at its current pose
    c = bev_xy(rx, ry, ox, oy, s)
    tri = np.array([[rx + 0.5 * np.cos(rth), ry + 0.5 * np.sin(rth)],
                    [rx + 0.3 * np.cos(rth + 2.5), ry + 0.3 * np.sin(rth + 2.5)],
                    [rx + 0.3 * np.cos(rth - 2.5), ry + 0.3 * np.sin(rth - 2.5)]])
    cv2.fillPoly(img, [np.array([bev_xy(a, b, ox, oy, s) for a, b in tri])], (255, 255, 255))
    # field of view of the front camera (estimated, ~94 deg horizontal for f=692 on 1280 px)
    for sgn in (-1, 1):
        a = rth + sgn * 0.82
        cv2.line(img, c, bev_xy(rx + 7 * np.cos(a), ry + 7 * np.sin(a), ox, oy, s), (90, 90, 40), 1)
    gx, gy = ep["goal_position"]
    cv2.drawMarker(img, bev_xy(gx, gy, ox, oy, s), (0, 215, 255), cv2.MARKER_STAR, 14, 2)
    for pid, tr in ep["people_trajectories"].items():
        a = np.array(tr)[:, 1:3]
        col = COL.get(pid, (200, 200, 200))
        p = [bev_xy(x, y, ox, oy, s) for x, y in a]
        cv2.polylines(img, [np.array(p)], False, tuple(int(v * 0.5) for v in col), 1)
        px, py = _interp(t, ts, a)
        cv2.circle(img, bev_xy(px, py, ox, oy, s), 8, col, -1)
        cv2.putText(img, f"p{pid} {labels[pid]}", (bev_xy(px, py, ox, oy, s)[0] + 10, bev_xy(px, py, ox, oy, s)[1]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    cv2.putText(img, "STARS released data (episode-start robot frame)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.putText(img, "white = robot, star = goal, yellow lines = est. camera FOV", (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 170), 1)
    return img


def draw_cam(im, z, A, f, pids):
    sc = W_CAM / im.shape[1]
    out = cv2.resize(im, (W_CAM, int(im.shape[0] * sc)))
    for p, pid in enumerate(pids):
        col = COL.get(pid, (200, 200, 200))
        pf = A["frames"][f]["persons"][pid]
        if pf["uv"] and pf["expected_visible"]:
            u, v = int(pf["uv"][0] * sc), int(pf["uv"][1] * sc)
            cv2.drawMarker(out, (u, v), col, cv2.MARKER_CROSS, 22, 2)
        if not z["track_present"][p, f]:
            continue
        b = (z["box"][p, f] * sc).astype(int)
        cv2.rectangle(out, (b[0], b[1]), (b[2], b[3]), col, 2)
        if z["head_valid"][p, f]:
            cue = f"head {np.degrees(z['head_yaw_camera'][p, f]):+.0f}deg (face seen)"
        elif z["body_valid"][p, f]:
            cue = f"body {np.degrees(z['body_yaw_camera'][p, f]):+.0f}deg (no face)"
        else:
            cue = "no cue"
        cv2.putText(out, f"p{pid} trk{A['persons'][pid]['track']} {cue}", (b[0], max(16, b[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
        if z["pose_detected"][p, f]:
            k = z["kp2d"][p, f] * sc
            for a, c in LIMBS:
                cv2.line(out, tuple(int(t) for t in k[a]), tuple(int(t) for t in k[c]), (255, 200, 0), 2)
            for i in range(33):
                cv2.circle(out, tuple(int(t) for t in k[i]), 3, (0, 0, 255) if z["vis"][p, f, i] > MIN_EAR_VIS else (150, 150, 150), -1)
    cv2.putText(out, "matched SCAND /image_raw frame; cross = released STARS position via ESTIMATED camera model", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return out


def draw_strip(z, A, f, pids):
    F = z["track_present"].shape[1]
    img = np.full((H_STRIP, W_BEV + W_CAM, 3), 20, np.uint8)
    x0, x1 = 210, W_BEV + W_CAM - 20
    rows = [("expected visible", None), ("track", "track_present"), ("pose", "pose_detected"), ("head (face)", "head_valid"), ("body", "body_valid")]
    h = 26
    for pi, pid in enumerate(pids):
        col = COL.get(pid, (200, 200, 200))
        y0 = 8 + pi * (h * 2.6 + 4) * 0 + pi * 0
    block = (H_STRIP - 12) // len(pids)
    for pi, pid in enumerate(pids):
        col = COL.get(pid, (200, 200, 200))
        top = 6 + pi * block
        cv2.putText(img, f"p{pid} [{A['persons'][pid]['status']}]", (6, top + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
        rh = (block - 8) // len(rows)
        for ri, (name, key) in enumerate(rows):
            y = top + ri * rh
            cv2.putText(img, name, (122, y + rh - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (170, 170, 170), 1)
            for g in range(F):
                on = A["frames"][g]["persons"][pid]["expected_visible"] if key is None else z[key][pi, g]
                xa, xb = x0 + (x1 - x0) * g // F, x0 + (x1 - x0) * (g + 1) // F
                cv2.rectangle(img, (xa, y + 1), (max(xa + 1, xb - 1), y + rh - 2), col if on else (45, 45, 45), -1)
    cx = x0 + (x1 - x0) * f // F
    cv2.line(img, (cx, 0), (cx, H_STRIP), (255, 255, 255), 2)
    return img


def render(episode, split="train", scene=None):
    scene = scene or "_".join(episode.split("_")[:3])
    ep = json.loads((STARS / split / "ssub" / scene / f"episode_{episode.split('_')[-1]}.json").read_text())
    al = align_stars_episode(STARS / split / "ssub" / scene / f"episode_{episode.split('_')[-1]}.json")
    ts_rows = np.array(al["row_bag_ns"], np.int64)
    A = json.loads((AL / f"association_{episode}.json").read_text())
    z = np.load(AL / "features" / f"{episode}.npz")
    pids = [str(x) for x in z["person_ids"]]
    labels = ep["people_action_labels"]
    tmp = AL / "overlays" / f"{episode}_compare"
    tmp.mkdir(parents=True, exist_ok=True)
    t0 = ts_rows[0]
    ts = (ts_rows - t0) / 1e9
    paths = []
    for f, fr in enumerate(A["frames"]):
        t = (fr["bag_ns"] - t0) / 1e9
        im = cv2.imread(str(AL / fr["file"]))
        cam = draw_cam(im, z, A, f, pids)
        bev = draw_bev(ep, ts, float(np.clip(t, ts[0], ts[-1])), labels, A)
        top = np.zeros((H_TOP, W_BEV + W_CAM, 3), np.uint8)
        top[:, :W_BEV] = bev
        top[:cam.shape[0], W_BEV:] = cam
        strip = draw_strip(z, A, f, pids)
        canvas = np.vstack([top, strip])
        cv2.putText(canvas, f"{episode}  frame {f}/{len(A['frames']) - 1}  t={t:.2f}s  (associations pending your review)", (10, canvas.shape[0] - H_STRIP - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        q = tmp / f"{f:04d}.jpg"
        cv2.imwrite(str(q), canvas)
        paths.append(q)
    out = Path(__file__).resolve().parents[2] / "reports" / f"compare_{episode}.mp4"
    encode_video(paths, out, hold=1 / 30)
    return out


if __name__ == "__main__":
    print(render(sys.argv[1]))
