"""Stage 1.2: position-to-position matching test on a pilot episode.

Compares the pixel-model association (associate.py) with an independent depth-based one: each tracked detection is
lifted to a robot-frame position (indoor metric depth) and matched to the supplied STARS people (already in each frame's
robot frame) by mean Euclidean distance over the window, Hungarian assignment. Reports agreement and margins.
Usage: python -m scand_hst.matching_test 67_Spot_0_200 [indoor|outdoor]
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .associate import AL
from .depth_lift import Depth, lift, ground_plane

WS = Path(__file__).resolve().parents[3]


def run(name, kind):
    A = json.loads((AL / f"association_{name}.json").read_text())
    pids = sorted(A["persons"], key=int)
    d = Depth(kind)
    pair = {}
    for fr in A["frames"]:
        vis = [p for p in pids if fr["persons"][p]["expected_visible"]]
        if not vis or not fr["detections"]:
            continue
        depth = d(cv2.imread(str(AL / fr["file"])))
        for det in fr["detections"]:
            if det["track"] < 0:
                continue
            pd_, gp = lift(depth, det["box"]), ground_plane(det["box"])
            for p in vis:
                gx, gy = fr["persons"][p]["x"], fr["persons"][p]["y"]
                pair.setdefault((p, det["track"]), {"depth": [], "ground": []})
                if pd_ is not None:
                    pair[(p, det["track"])]["depth"].append(float(np.hypot(pd_[0] - gx, pd_[1] - gy)))
                if gp is not None:
                    pair[(p, det["track"])]["ground"].append(float(np.hypot(gp[0] - gx, gp[1] - gy)))
    out = {"episode": name, "depth_model": kind, "methods": {}}
    for m in ("depth", "ground"):
        tracks = sorted({k[1] for k in pair if len(pair[k][m]) >= 3})
        cost = np.full((len(pids), len(tracks)), 1e3)
        for (p, t), v in pair.items():
            if len(v[m]) >= 3:
                cost[pids.index(p), tracks.index(t)] = np.mean(v[m])
        ri, ci = linear_sum_assignment(cost)
        res = {}
        for i, j in zip(ri, ci):
            others = np.sort(np.delete(cost[i], j))
            res[pids[i]] = {"track": tracks[j], "mean_dist_m": float(cost[i, j]),
                            "n_frames": len(pair[(pids[i], tracks[j])][m]),
                            "margin_m": float(others[0] - cost[i, j]) if len(others) else None}
        out["methods"][m] = res
    out["pixel_model_association"] = {p: {"track": r.get("track"), "status": r["status"]} for p, r in A["persons"].items()}
    (WS / "scand-hst" / "reports" / f"matching_test_{name}_{kind}.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "indoor"), indent=1))
