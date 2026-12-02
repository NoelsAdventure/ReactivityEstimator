"""Stage 1.2: associate STARS pedestrian trajectories with detected people across a whole window.

For one aligned STARS episode (see align.py):
  1. cache every camera frame between the first and last row (raw JPEG bytes from the bag, lossless);
  2. detect + track people (YOLO + ByteTrack);
  3. express each supplied person trajectory in the robot frame of every frame (odom pose at the frame
     time; person positions interpolated linearly between the 20 rows) and project with the ESTIMATED
     camera model from calib.py;
  4. score every (person, track) pair over the frames where the person is expected to be visible,
     assign tracks with the Hungarian algorithm, and report margins and ID switches.
A robot-path match does not establish pedestrian identity; this module only produces evidence and
ambiguity flags. Nothing is accepted automatically: `status` is one of
  'candidate' (clear margin and enough frames), 'ambiguous', 'not_visible'.

Usage: python -m scand_hst.associate <train|val> <scene> <frame_idx>   e.g. train 67_Spot_0 200
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .align import STARS, align_stars_episode, load_cache, wrap
from .bag_inventory import BAG_DIR, recording_number

WS = Path(__file__).resolve().parents[3]
AL = WS / "datasets" / "scand_stars_aligned" / "v0_pilot"
CAL = json.loads((WS / "scand-hst" / "reports" / "camera_calibration.json").read_text())["params"]
DETECTOR = Path("/home/nail/Documents/TRAN2026/ultralytics/yolo12m.pt")
SIG_U, SIG_V = 70.0, 35.0  # px scale of the estimated model's median error
MIN_X, MARGIN = 1.0, 40
IMG_W, IMG_H = 1280, 720
MIN_FRAMES, MIN_MARGIN = 8, 0.5  # evidence thresholds, set on this pilot; unvalidated beyond it


def cache_frames(episode, rec, t0_ns, t1_ns):
    """Write raw JPEG bytes for all /image_raw frames in [t0, t1]; return [(bag_ns, path)]."""
    from rosbags.highlevel import AnyReader

    d = AL / "frames" / episode
    d.mkdir(parents=True, exist_ok=True)
    bag = next(p for p in BAG_DIR.glob("*.bag") if recording_number(p) == rec)
    out = []
    with AnyReader([bag]) as r:
        conns = [c for c in r.connections if c.topic == "/image_raw/compressed"]
        for c, t, raw in r.messages(connections=conns, start=int(t0_ns), stop=int(t1_ns) + 1):
            p = d / f"{int(t)}.jpg"
            if not p.exists():
                p.write_bytes(bytes(r.deserialize(raw, c.msgtype).data))
            out.append((int(t), p))
    return out


def detect_and_track(frames):
    import cv2
    from ultralytics import YOLO

    model = YOLO(str(DETECTOR))
    dets = []
    for t, p in frames:
        img = cv2.imread(str(p))
        r = model.track(img, persist=True, tracker="bytetrack.yaml", classes=[0], conf=0.25, verbose=False)[0]
        boxes = r.boxes
        ids = boxes.id.int().cpu().numpy() if boxes.id is not None else np.full(len(boxes), -1)
        dets.append([
            {"track": int(i), "box": [float(v) for v in b], "conf": float(c)}
            for i, b, c in zip(ids, boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy())
        ])
    return dets


def robot_pose_at(odom, t_ns):
    """Interpolated (x, y, yaw) of the odom pose at bag time t_ns."""
    ts = odom[:, 0]
    x = np.interp(t_ns, ts, odom[:, 2])
    y = np.interp(t_ns, ts, odom[:, 3])
    yaw = np.interp(t_ns, ts, np.unwrap(odom[:, 4]))
    return x, y, yaw


def person_in_frame(ep_json, align, odom, t_ns):
    """Person positions (id -> (x, y) in the camera-time robot frame), interpolating rows linearly."""
    rows_t = odom[align["odom_idx"], 0]
    start = align["candidates"][0]["start_odom_idx"]
    sx, sy, syaw = odom[start, 2], odom[start, 3], odom[start, 4]
    rx, ry, ryaw = robot_pose_at(odom, t_ns)
    # robot pose of this frame in the episode-start frame
    c0, s0 = np.cos(syaw), np.sin(syaw)
    px, py = c0 * (rx - sx) + s0 * (ry - sy), -s0 * (rx - sx) + c0 * (ry - sy)
    pyaw = wrap(ryaw - syaw)
    c, s = np.cos(pyaw), np.sin(pyaw)
    out = {}
    for pid, tr in ep_json["people_trajectories"].items():
        a = np.array(tr)
        gx, gy = np.interp(t_ns, rows_t, a[:, 1]), np.interp(t_ns, rows_t, a[:, 2])
        dx, dy = gx - px, gy - py
        out[pid] = (c * dx + s * dy, -s * dx + c * dy)
    return out


def project(x, y):
    return CAL["cx"] - CAL["f"] * y / x, CAL["cy"] + CAL["f"] * CAL["camera_height_m"] / x


def pair_cost(pred_uv, box):
    u, v = pred_uv
    bu, bv = (box[0] + box[2]) / 2, box[3]
    return float(np.hypot((u - bu) / SIG_U, (v - bv) / SIG_V))


def associate(ep_json, align, odom, frames, dets):
    pids = sorted(ep_json["people_trajectories"])
    per_frame = []  # per frame: {pid: {expected, uv, best_track, best_cost}}
    pair = {}  # (pid, track) -> list of costs
    for (t, _), fd in zip(frames, dets):
        pos = person_in_frame(ep_json, align, odom, t)
        row = {}
        for pid in pids:
            x, y = pos[pid]
            exp = x > MIN_X
            uv = project(x, y) if exp else (None, None)
            exp = exp and -MARGIN <= uv[0] <= IMG_W + MARGIN and 0 <= uv[1] <= IMG_H + 3 * MARGIN
            best = (None, None)
            if exp and fd:
                costs = [(pair_cost(uv, d["box"]), d["track"]) for d in fd if d["track"] >= 0]
                for cst, trk in costs:
                    pair.setdefault((pid, trk), []).append(cst)
                if costs:
                    best = min(costs)
            row[pid] = {"x": float(x), "y": float(y), "expected_visible": bool(exp),
                        "uv": [float(uv[0]), float(uv[1])] if exp else None,
                        "best_cost": best[0], "best_track": best[1]}
        per_frame.append(row)
    tracks = sorted({k[1] for k in pair})
    score = {k: (float(np.mean(v)), len(v)) for k, v in pair.items() if len(v) >= 3}
    result = {}
    if tracks and score:
        cost = np.full((len(pids), len(tracks)), 1e3)
        for (pid, trk), (m, n) in score.items():
            cost[pids.index(pid), tracks.index(trk)] = m
        ri, ci = linear_sum_assignment(cost)
        assigned = {pids[i]: tracks[j] for i, j in zip(ri, ci) if cost[i, j] < 1e3}
    else:
        cost, assigned = None, {}
    for pid in pids:
        n_exp = sum(f[pid]["expected_visible"] for f in per_frame)
        trk = assigned.get(pid)
        if trk is None:
            result[pid] = {"status": "not_visible" if n_exp == 0 else "ambiguous", "n_expected_visible": n_exp,
                           "track": None, "reason": "no track with enough overlapping evidence"}
            continue
        m, n = score[(pid, trk)]
        others = sorted(s[0] for (p, t), s in score.items() if p == pid and t != trk)
        margin = (others[0] - m) if others else float("inf")
        switches = sum(1 for f in per_frame
                       if f[pid]["best_track"] is not None and f[pid]["best_track"] != trk)
        ok = n >= MIN_FRAMES and margin >= MIN_MARGIN
        result[pid] = {
            "status": "candidate" if ok else "ambiguous",
            "track": int(trk), "mean_cost": m, "n_frames_scored": n, "n_expected_visible": n_exp,
            "margin_to_next_track": margin if np.isfinite(margin) else None,
            "n_frames_best_detection_is_other_track": switches,
            "label": ep_json["people_action_labels"][pid],
        }
    return result, per_frame, assigned


def draw_overlay(frames, dets, per_frame, assigned, labels, out_dir):
    import cv2

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    inv = {v: k for k, v in assigned.items()}
    for i, ((t, p), fd, row) in enumerate(zip(frames, dets, per_frame)):
        im = cv2.imread(str(p))
        for d in fd:
            b = [int(v) for v in d["box"]]
            pid = inv.get(d["track"])
            col = (0, 220, 0) if pid else (170, 170, 170)
            cv2.rectangle(im, (b[0], b[1]), (b[2], b[3]), col, 3 if pid else 1)
            cv2.putText(im, f"trk{d['track']}" + (f" = p{pid} [{labels[pid]}]" if pid else ""), (b[0], max(14, b[1] - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
        for pid, r in row.items():
            if r["expected_visible"]:
                u, v = int(r["uv"][0]), int(r["uv"][1])
                cv2.drawMarker(im, (u, min(v, IMG_H - 5)), (0, 0, 255), cv2.MARKER_CROSS, 24, 3)
                cv2.putText(im, f"p{pid} pred x={r['x']:.1f}", (u + 10, min(v, IMG_H - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
            else:
                cv2.putText(im, f"p{pid} not in view (x={r['x']:.1f}, y={r['y']:.1f})", (10, 30 + 22 * int(pid) % 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 255), 1)
        cv2.putText(im, f"frame {i}/{len(frames) - 1}", (10, IMG_H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        q = out_dir / f"{i:04d}.jpg"
        cv2.imwrite(str(q), im)
        paths.append(q)
    return paths


def encode_video(paths, out, hold=0.0667):
    import subprocess

    import imageio_ffmpeg

    lst = out.with_suffix(".txt")
    lst.write_text("".join(f"file '{p}'\nduration {hold}\n" for p in paths))
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                    "-i", str(lst), "-vf", "fps=15,format=yuv420p", "-c:v", "libx264", str(out)], check=True)
    lst.unlink()


def run(split, scene, frame_idx, video=True):
    path = STARS / split / "ssub" / scene / f"episode_{frame_idx}.json"
    ep = json.loads(path.read_text())
    al = align_stars_episode(path)
    odom, image = load_cache(al["recording"])
    rows_t = odom[al["odom_idx"], 0]
    frames = cache_frames(ep["episode_name"], al["recording"], rows_t[0], rows_t[-1])
    dets = detect_and_track(frames)
    res, per_frame, assigned = associate(ep, al, odom, frames, dets)
    out = {"episode": ep["episode_name"], "split": split, "n_frames": len(frames),
           "alignment": {k: al[k] for k in ("recording", "unique", "xy_err_m", "duration_s")},
           "alignment_start_odom_idx": al["candidates"][0]["start_odom_idx"],
           "alignment_runner_up_resid_m": al["candidates"][1]["mean_resid_m"],
           "persons": res,
           "frames": [{"bag_ns": t, "file": str(p.relative_to(AL)), "persons": row, "detections": fd}
                      for (t, p), fd, row in zip(frames, dets, per_frame)]}
    (AL / f"association_{ep['episode_name']}.json").write_text(json.dumps(out))
    if video:
        paths = draw_overlay(frames, dets, per_frame, assigned, ep["people_action_labels"],
                             AL / "overlays" / ep["episode_name"])
        encode_video(paths, WS / "scand-hst" / "reports" / f"overlay_{ep['episode_name']}.mp4")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("split")
    ap.add_argument("scene")
    ap.add_argument("frame_idx")
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    o = run(a.split, a.scene, a.frame_idx, video=not a.no_video)
    print("episode", o["episode"], "frames", o["n_frames"], "alignment unique:", o["alignment"]["unique"])
    for pid, r in o["persons"].items():
        print(pid, json.dumps(r))
