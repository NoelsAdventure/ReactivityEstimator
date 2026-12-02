"""Stage 1.2: align STARS episodes / SNS clips to SCAND bag odometry and camera frames.

Two anchors, both resolved against odometry cached by bag_cache.py:
  * STARS episode: 20 robot rows [idx, x, y, theta] in the robot frame at the first row.
    Search every odom sample as the start; report best and competing starts.
  * SNS clip: traj_data.pkl holds global odom positions per processed frame.
Camera frames are attached by nearest bag timestamp to the matched odom sample; for SNS clips the
released JPEGs are verified against decoded bag frames (pixel MSE) rather than assumed.

Usage: python -m scand_hst.align pilot     # writes reports/alignment_pilot.json
"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from .bag_cache import CACHE
from .bag_inventory import BAG_DIR, recording_number

WS = Path(__file__).resolve().parents[3]
STARS = WS / "datasets" / "stars_release" / "dataset_split"
SNS = WS / "datasets" / "socialnav_sub" / "data"


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def load_cache(recording):
    z = np.load(CACHE / f"rec{recording}.npz")
    return z["odom"], z["image"]


def load_ns(recording):
    """Exact int64 bag receive times (odom, image)."""
    z = np.load(CACHE / f"rec{recording}.npz")
    return z["odom_ns"], z["image_ns"]


def to_robot_frame(xy, yaw, j):
    c, s = np.cos(yaw[j]), np.sin(yaw[j])
    dx = xy - xy[j]
    return np.stack([c * dx[:, 0] + s * dx[:, 1], -s * dx[:, 0] + c * dx[:, 1]], 1), wrap(yaw - yaw[j])


def match_robot_rows(rows, odom, min_separation=30, top=5):
    """rows: (N, 3) x, y, theta in the robot frame at row 0. Returns candidates sorted by residual.

    Residual is the mean distance from each row to the odom path starting at the candidate.
    Candidates closer than `min_separation` odom samples to a better one are merged.
    """
    xy, yaw = odom[:, 2:4], odom[:, 4]
    plen = np.hypot(*np.diff(rows[:, :2], axis=0).T).sum()
    seg_all = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    out = []
    for j in range(len(xy) - 1):
        remaining = seg_all[-1] - seg_all[j]
        if remaining < plen * 0.9:
            continue
        end = int(np.searchsorted(seg_all, seg_all[j] + plen * 1.3))
        p, _ = to_robot_frame(xy[j:end + 1], yaw[j:end + 1], 0)
        dist = np.hypot(p[None, :, 0] - rows[:, None, 0], p[None, :, 1] - rows[:, None, 1])
        out.append((float(dist.min(1).mean()), float(dist.min(1).max()), j))
    out.sort()
    picked = []
    for cand in out:
        if all(abs(cand[2] - c[2]) > min_separation for c in picked):
            picked.append(cand)
        if len(picked) == top:
            break
    return [{"start_odom_idx": c[2], "mean_resid_m": c[0], "max_resid_m": c[1]} for c in picked]


def row_odom_indices(rows, odom, start):
    """Exact odom sample for each row, given the matched start."""
    xy, yaw = odom[:, 2:4], odom[:, 4]
    p, th = to_robot_frame(xy, yaw, start)
    idx = [int(np.argmin(np.hypot(p[:, 0] - r[0], p[:, 1] - r[1]))) for r in rows]
    err = max(float(np.hypot(p[i, 0] - r[0], p[i, 1] - r[1])) for i, r in zip(idx, rows))
    terr = max(float(abs(wrap(th[i] - r[2]))) for i, r in zip(idx, rows))
    return idx, err, terr


def nearest_image(image_times, odom_time):
    j = int(np.argmin(np.abs(image_times - odom_time)))
    return j, float(image_times[j] - odom_time) / 1e9


def align_stars_episode(path):
    ep = json.loads(Path(path).read_text())
    rec = int(ep["scene"].split("_")[0])
    odom, image = load_cache(rec)
    rows = np.array(ep["robot_trajectory"])[:, 1:]
    cands = match_robot_rows(rows, odom)
    best = cands[0]
    idx, err, terr = row_odom_indices(rows, odom, best["start_odom_idx"])
    t = (odom[idx, 0] - odom[0, 0]) / 1e9
    frames = [nearest_image(image[:, 0], odom[i, 0]) for i in idx]
    odom_ns, _ = load_ns(rec)
    return {
        "row_bag_ns": [int(odom_ns[i]) for i in idx],
        "episode": ep["episode_name"],
        "recording": rec,
        "candidates": cands,
        "unique": cands[0]["mean_resid_m"] < 1e-3 and (len(cands) < 2 or cands[1]["mean_resid_m"] > 1e-2),
        "odom_idx": idx,
        "xy_err_m": err,
        "theta_err_rad": terr,
        "t_rel_bag_s": [round(float(x), 4) for x in t],
        "duration_s": float(t[-1] - t[0]),
        "stride_samples": np.diff(idx).tolist(),
        "image_idx": [f[0] for f in frames],
        "image_dt_s": [round(f[1], 4) for f in frames],
        "people": sorted(ep["people_trajectories"]),
        "labels": ep["people_action_labels"],
    }


def align_sns_clip(clip):
    rec = int(clip.split("_")[0])
    odom, image = load_cache(rec)
    pos = pickle.load(open(SNS / "front_view" / clip / "traj_data.pkl", "rb"))["position"]
    xy = odom[:, 2:4]
    idx, multi = [], 0
    for p in pos:
        c = np.where((np.abs(xy - p) < 1e-9).all(1))[0]
        multi += len(c) != 1
        idx.append(int(c[0]) if len(c) else int(np.argmin(np.hypot(*(xy - p).T))))
    jpgs = sorted(int(f.stem) for f in (SNS / "front_view" / clip).glob("*.jpg"))
    frames = {k: nearest_image(image[:, 0], odom[idx[k], 0]) for k in jpgs}
    return {
        "clip": clip,
        "recording": rec,
        "n_processed_frames": len(pos),
        "n_without_unique_exact_match": multi,
        "first_odom_idx": idx[0],
        "stride_counts": {int(k): int(v) for k, v in zip(*np.unique(np.diff(idx), return_counts=True))},
        "clip_frames": jpgs,
        "clip_odom_idx": {k: idx[k] for k in jpgs},
        "clip_image_idx": {k: v[0] for k, v in frames.items()},
        "clip_image_dt_s": {k: round(v[1], 4) for k, v in frames.items()},
    }


def verify_sns_jpegs(clip, tol_mse=20.0):
    """Decode bag frames around the clip and compare to the released JPEGs (pixel MSE)."""
    import cv2
    from rosbags.highlevel import AnyReader

    a = align_sns_clip(clip)
    rec = a["recording"]
    odom, _ = load_cache(rec)
    bag = next(p for p in BAG_DIR.glob("*.bag") if recording_number(p) == rec)
    ts = [odom[i, 0] for i in a["clip_odom_idx"].values()]
    lo, hi = int(min(ts) - 1.5e9), int(max(ts) + 1.5e9)
    frames = []
    with AnyReader([bag]) as r:
        conns = [c for c in r.connections if c.topic == "/image_raw/compressed"]
        for c, t, raw in r.messages(connections=conns, start=lo, stop=hi):
            m = r.deserialize(raw, c.msgtype)
            frames.append((t, cv2.imdecode(np.frombuffer(m.data, np.uint8), cv2.IMREAD_COLOR)))
    out = {}
    for k in a["clip_frames"]:
        s = cv2.imread(str(SNS / "front_view" / clip / f"{k}.jpg")).astype(np.float32)
        errs = np.array([np.mean((im.astype(np.float32) - s) ** 2) if im.shape == s.shape else np.inf for _, im in frames])
        order = np.argsort(errs)
        best_t = frames[order[0]][0]
        out[k] = {
            "best_mse": float(errs[order[0]]),
            "runner_up_mse": float(errs[order[1]]),
            "best_bag_ns": int(best_t),
            "dt_to_odom_s": float((best_t - odom[a["clip_odom_idx"][k], 0]) / 1e9),
            "ok": bool(errs[order[0]] < tol_mse < errs[order[1]]),
        }
    a["jpeg_verification"] = out
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["pilot"])
    ap.add_argument("--out", default=str(WS / "scand-hst" / "reports" / "alignment_pilot.json"))
    args = ap.parse_args()
    res = {
        "train_episode": align_stars_episode(STARS / "train" / "ssub" / "67_Spot_0" / "episode_200.json"),
        "sns_clip": verify_sns_jpegs("101_Spot_1_155"),
    }
    Path(args.out).write_text(json.dumps(res, indent=1))
    e, c = res["train_episode"], res["sns_clip"]
    print("episode", e["episode"], "unique:", e["unique"], "start", e["candidates"][0]["start_odom_idx"],
          "duration", round(e["duration_s"], 3), "xy_err", e["xy_err_m"])
    print("runner-up resid", e["candidates"][1]["mean_resid_m"])
    print("clip", c["clip"], "jpegs ok:", all(v["ok"] for v in c["jpeg_verification"].values()),
          "max |dt|", max(abs(v["dt_to_odom_s"]) for v in c["jpeg_verification"].values()))


if __name__ == "__main__":
    main()
