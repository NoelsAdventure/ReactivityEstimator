"""Cache odometry, localization and camera timestamps from a SCAND bag (no image decoding).

Usage: python -m scand_hst.bag_cache --recording 67
Output: datasets/scand_stars_aligned/v0_pilot/bag_cache/rec<N>.npz
"""

import argparse
import math
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader

from .bag_inventory import BAG_DIR, WS, recording_number

CACHE = WS / "datasets" / "scand_stars_aligned" / "v0_pilot" / "bag_cache"
IMAGE_TOPIC = "/image_raw/compressed"


def yaw_from_quat(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def stamp_ns(msg, bag_ns):
    """Header stamp in ns if present and sane, else NaN; bag receive time is stored separately."""
    h = getattr(msg, "header", None)
    if h is None:
        return float("nan")
    s = h.stamp.sec * 10**9 + h.stamp.nanosec
    return float(s) if s > 0 else float("nan")


def cache_bag(path):
    odom, loc, img = [], [], []
    with AnyReader([path]) as r:
        conns = [c for c in r.connections if c.topic in ("/odom", "/localization", IMAGE_TOPIC)]
        for conn, t, raw in r.messages(connections=conns):
            msg = r.deserialize(raw, conn.msgtype)
            if conn.topic == "/odom":
                p, q = msg.pose.pose.position, msg.pose.pose.orientation
                odom.append((t, stamp_ns(msg, t), p.x, p.y, yaw_from_quat(q)))
            elif conn.topic == "/localization":
                loc.append((t, msg.pose.x, msg.pose.y, msg.pose.theta))
            else:
                img.append((t, stamp_ns(msg, t)))
    return {
        "odom": np.array(odom, dtype=np.float64),  # bag_ns, header_ns, x, y, yaw (times lose ns precision)
        "localization": np.array(loc, dtype=np.float64),  # bag_ns, x, y, theta
        "image": np.array(img, dtype=np.float64),  # bag_ns, header_ns
        "odom_ns": np.array([o[0] for o in odom], dtype=np.int64),  # exact bag receive times
        "image_ns": np.array([i[0] for i in img], dtype=np.int64),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recording", type=int, required=True)
    args = ap.parse_args()
    path = next(p for p in BAG_DIR.glob("*.bag") if recording_number(p) == args.recording)
    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / f"rec{args.recording}.npz"
    arrays = cache_bag(path)
    np.savez_compressed(out, **arrays, bag=path.name)
    for k, v in arrays.items():
        print(k, v.shape)
    print("wrote", out)


if __name__ == "__main__":
    main()
