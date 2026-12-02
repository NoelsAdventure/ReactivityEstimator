"""Stage 1.2: per-bag topic/time inventory for SCAND ROS1 bags (metadata only, no message decoding).

Usage: python -m scand_hst.bag_inventory [--bags 67 101 | --all] [--out reports/bag_inventory.json]
Topics are discovered per bag; nothing is hard-coded.
"""

import argparse
import json
import re
from pathlib import Path

from rosbags.highlevel import AnyReader

WS = Path(__file__).resolve().parents[3]
BAG_DIR = WS / "datasets" / "scand" / "random_mdps"


def recording_number(path):
    m = re.search(r"_(\d+)\.bag$", path.name)
    return int(m.group(1)) if m else None


def inspect_bag(path):
    with AnyReader([path]) as r:
        topics = {}
        for c in r.connections:
            t = topics.setdefault(c.topic, {"msgtype": c.msgtype, "count": 0})
            t["count"] += c.msgcount
        dur = (r.duration or 0) / 1e9
        return {
            "file": path.name,
            "recording": recording_number(path),
            "size_bytes": path.stat().st_size,
            "start_ns": r.start_time,
            "end_ns": r.end_time,
            "duration_s": dur,
            "topics": topics,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bags", nargs="*", type=int, help="recording numbers")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", default=str(WS / "scand-hst" / "reports" / "bag_inventory.json"))
    args = ap.parse_args()

    paths = sorted(BAG_DIR.glob("*.bag"), key=lambda p: recording_number(p) or -1)
    if not args.all:
        want = set(args.bags or [67, 101])
        paths = [p for p in paths if recording_number(p) in want]
    out = [inspect_bag(p) for p in paths]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    for b in out:
        print(f"\n{b['file']} rec={b['recording']} {b['duration_s']:.1f}s")
        for t, v in sorted(b["topics"].items()):
            print(f"  {v['count']:>7}  {t}  [{v['msgtype']}]")


if __name__ == "__main__":
    main()
