"""Bird's-eye review video: raw lidar + per-scan detections vs tracked lidar vs tracked camera, plus the camera frame.

All panels are in the robot frame at the frame's time (x forward = up, y left = left), 14 m radius.
  A  raw Velodyne points + VoxelNeXt pedestrian boxes of THIS scan only (score >= SCORE, no tracking).
  B  lidar tracks: the same boxes re-tracked here (odom frame, gap 8 scans, gate 1.0 m) with IDs and 3 s trails.
  C  camera tracks: YOLO+ByteTrack foot-points through the ground-plane model (extrinsics ESTIMATED) with IDs and trails;
     only valid positions (box not cut off at the bottom, range < 25 m). Wedge = approximate camera FOV.
Grey rings in B/C show the other sensor's current detections for comparison. Nothing here is a verified label.

Usage: python -m scand_hst.bev_video --recording 67 --start 20 --seconds 40
"""

import argparse
import colorsys
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .associate import encode_video
from .bag_inventory import BAG_DIR, recording_number
from .bulk import track_clusters

ROOT = Path(__file__).resolve().parents[3]
BULK = ROOT / "datasets/scand_stars_aligned/v1_bulk"
REPORTS = ROOT / "scand-hst/reports"
SCORE, RANGE, P = 0.3, 14.0, 560
TRAIL_S, MIN_HITS = 3.0, 3
HALF_FOV = np.deg2rad(45)  # approximate; fx=623 on 1280 px gives ~92 deg


def color(i):
    r, g, b = colorsys.hsv_to_rgb((i * 0.61803) % 1.0, 0.75, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def to_robot(ox, oy, pose):
    x, y, a = pose
    dx, dy = ox - x, oy - y
    return np.cos(a) * dx + np.sin(a) * dy, -np.sin(a) * dx + np.cos(a) * dy


def px(x, y):
    s = (P / 2 - 10) / RANGE
    return int(P / 2 - y * s), int(P / 2 - x * s)


def base_panel(title):
    img = np.full((P, P, 3), 26, np.uint8)
    s = (P / 2 - 10) / RANGE
    for r in (3, 6, 9, 12):
        cv2.circle(img, (P // 2, P // 2), int(r * s), (48, 48, 48), 1)
        cv2.putText(img, f"{r}m", (P // 2 + 3, P // 2 - int(r * s) + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (90, 90, 90), 1)
    cv2.line(img, (P // 2, 0), (P // 2, P), (40, 40, 40), 1)
    cv2.line(img, (0, P // 2), (P, P // 2), (40, 40, 40), 1)
    tri = np.array([px(0.35, 0), px(-0.2, 0.22), px(-0.2, -0.22)])
    cv2.fillPoly(img, [tri], (255, 255, 255))
    cv2.putText(img, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return img


def box_poly(b):
    c, s = np.cos(b["yaw_v"]), np.sin(b["yaw_v"])
    h = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * 0.5 * np.array([b["dx"], b["dy"]])
    return np.array([px(b["bx"] + c * u - s * v, b["by"] + s * u + c * v) for u, v in h])


def load_window(rec, t0, t1):
    from rosbags.highlevel import AnyReader

    from .lidar_det import raw_cloud

    bag = next(p for p in BAG_DIR.glob("*.bag") if recording_number(p) == rec)
    scans, imgs = {}, {}
    with AnyReader([bag]) as r:
        conns = [c for c in r.connections if c.topic in ("/velodyne_points", "/image_raw/compressed")]
        for c, t, raw in r.messages(connections=conns, start=int(t0), stop=int(t1)):
            m = r.deserialize(raw, c.msgtype)
            if c.topic == "/velodyne_points":
                scans[int(t)] = raw_cloud(m)[:, :3]
            else:
                imgs[int(t)] = np.frombuffer(bytes(m.data), np.uint8)
    return scans, imgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recording", type=int, default=67)
    ap.add_argument("--start", type=float, default=20.0, help="seconds from first scan")
    ap.add_argument("--seconds", type=float, default=40.0)
    a = ap.parse_args()
    d = BULK / f"rec{a.recording}"
    det = pd.read_parquet(d / "lidar_det.parquet")
    cam = pd.read_parquet(d / "camera_people.parquet")
    od = np.load(d / "odom.npz")["odom"]
    ot, oyaw = od[:, 0], np.unwrap(od[:, 3])
    pose_at = lambda t: (np.interp(t, ot, od[:, 1]), np.interp(t, ot, od[:, 2]), np.interp(t, ot, oyaw))

    scan_t = det.groupby("scan").t_ns.first()
    d3 = det[det.score >= SCORE].copy()
    # re-track >= SCORE boxes over the whole recording (scan ids with no box get no row, fine)
    scans_all = np.arange(int(det.scan.max()) + 1)
    tns = det.groupby("scan").t_ns.first().reindex(scans_all).ffill().bfill().values
    grp = {s: g for s, g in d3.groupby("scan")}
    rows = [[(r.ox, r.oy) for r in grp[s].itertuples()] if s in grp else [] for s in scans_all]
    ids = track_clusters(rows, tns, max_gap=8, gate=1.0)
    d3 = pd.concat([grp[s].assign(trk=ids[s]) for s in sorted(grp)])
    hits = d3.groupby("trk").size()

    t_first = int(scan_t.iloc[0]) + int(a.start * 1e9)
    t_last = t_first + int(a.seconds * 1e9)
    scans, imgs = load_window(a.recording, t_first - 2e8, t_last + 2e8)
    st = np.array(sorted(scans))
    st = st[(st >= t_first) & (st <= t_last)]
    it = np.array(sorted(imgs))
    ct = np.sort(cam.t_ns.unique())
    # scan time -> scan index: lidar_det rows carry t_ns
    t2scan = {int(t): int(s) for s, t in scan_t.items()}

    out = REPORTS / "frames_bev"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    trail_ns = int(TRAIL_S * 1e9)
    paths = []
    for k, t in enumerate(st):
        t = int(t)
        pose = pose_at(t)
        pts = scans[t]
        near = pts[np.hypot(pts[:, 0], pts[:, 1]) < RANGE]
        s = t2scan.get(t)
        cur = det[(det.scan == s) & (det.score >= SCORE)] if s is not None else det.iloc[:0]
        # ---- A raw lidar + per-scan boxes
        A = base_panel(f"A  raw lidar + VoxelNeXt boxes >= {SCORE} (this scan, no tracking)")
        zc = np.clip((near[:, 2] - near[:, 2].min()) / 2.5, 0, 1)
        for (x, y, _), z in zip(near, zc):
            u, v = px(x, y)
            if 0 <= u < P and 0 <= v < P:
                A[v, u] = (int(90 + 100 * z),) * 3
        for b in cur.to_dict("records"):
            c = (60, int(120 + 135 * min(b["score"], 1)), 255) if b["score"] < 0.6 else (60, 255, 120)
            cv2.polylines(A, [box_poly(b)], True, c, 2)
            u, v = px(b["bx"], b["by"])
            cv2.putText(A, f"{b['score']:.2f}", (u + 6, v - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, c, 1)
        # ---- B lidar tracked
        B = base_panel(f"B  lidar tracked (re-tracked >= {SCORE}, IDs seen >= {MIN_HITS}x)")
        hist = d3[(d3.t_ns <= t) & (d3.t_ns >= t - trail_ns)]
        for tid, g in hist.groupby("trk"):
            if hits[tid] < MIN_HITS:
                continue
            pr = np.array([to_robot(r.ox, r.oy, pose) for r in g.itertuples()])
            col = color(tid)
            pp = np.array([px(x, y) for x, y in pr])
            if len(pp) > 1:
                cv2.polylines(B, [pp], False, tuple(int(c * 0.6) for c in col), 2)
            if g.t_ns.iloc[-1] == t:
                cv2.circle(B, tuple(pp[-1]), 8, col, -1)
                cv2.putText(B, str(tid), (pp[-1][0] + 9, pp[-1][1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
        # ---- C camera tracked
        C = base_panel("C  camera tracked (ground-plane foot points)")
        for sg in (-1, 1):
            cv2.line(C, px(0, 0), px(RANGE * np.cos(HALF_FOV), sg * RANGE * np.sin(HALF_FOV)), (90, 90, 40), 1)
        tc = int(ct[np.argmin(np.abs(ct - t))]) if len(ct) else None
        cur_cam = cam[(cam.t_ns == tc) & cam.position_valid] if tc is not None and abs(tc - t) < 1.2e8 else cam.iloc[:0]
        hc = cam[(cam.t_ns <= (tc or 0)) & (cam.t_ns >= (tc or 0) - trail_ns) & cam.position_valid]
        for tid, g in hc.groupby("track"):
            pr = np.array([to_robot(r.ox, r.oy, pose) for r in g.itertuples()])
            col = color(tid)
            pp = np.array([px(x, y) for x, y in pr])
            if len(pp) > 1:
                cv2.polylines(C, [pp], False, tuple(int(c * 0.6) for c in col), 2)
            if (g.t_ns == tc).any() and abs(tc - t) < 1.2e8:
                cv2.circle(C, tuple(pp[-1]), 8, col, -1)
                cv2.putText(C, str(tid), (pp[-1][0] + 9, pp[-1][1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
        for r in cur_cam.itertuples():
            cv2.circle(B, px(r.rx, r.ry), 11, (150, 150, 150), 1)
        for r in cur.itertuples():
            cv2.circle(C, px(r.bx, r.by), 11, (150, 150, 150), 1)
        # ---- camera frame
        top = np.full((380, 3 * P, 3), 20, np.uint8)
        if len(it):
            ti = int(it[np.argmin(np.abs(it - t))])
            if abs(ti - t) < 6e7:
                im = cv2.imdecode(imgs[ti], cv2.IMREAD_COLOR)
                im = cv2.resize(im, (676, 380))
                for r in cam[(cam.t_ns == tc)].itertuples() if tc is not None and abs(tc - ti) < 1.2e8 else []:
                    col = color(r.track)
                    cv2.rectangle(im, (int(r.x0 * 676 / 1280), int(r.y0 * 380 / 720)), (int(r.x1 * 676 / 1280), int(r.y1 * 380 / 720)), col, 2)
                    cv2.putText(im, str(r.track), (int(r.x0 * 676 / 1280), int(r.y0 * 380 / 720) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
                top[:, :676] = im
        info = [f"rec {a.recording}   t = {(t - int(scan_t.iloc[0])) / 1e9:6.1f} s",
                f"lidar boxes >= {SCORE} this scan: {len(cur)}",
                f"camera people (valid pos) now: {len(cur_cam)}",
                "A: raw points (brightness = height) and per-scan boxes",
                "B: lidar track IDs, trails 3 s, grey ring = camera person",
                "C: camera track IDs, trails 3 s, grey ring = lidar box",
                "wedge in C = approximate camera FOV",
                "camera range runs ~1.5 m longer than lidar (unresolved)",
                "UNVERIFIED: track IDs break; no STARS link yet"]
        for i, line in enumerate(info):
            cv2.putText(top, line, (700, 40 + 38 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1)
        frame = np.vstack([top, np.hstack([A, B, C])])
        f = out / f"{k:05d}.png"
        cv2.imwrite(str(f), frame)
        paths.append(f)
    vid = REPORTS / f"bev_rec{a.recording}_{int(a.start)}s.mp4"
    encode_video(paths, vid, hold=0.1)
    print("frames", len(paths), "->", vid)


if __name__ == "__main__":
    main()
