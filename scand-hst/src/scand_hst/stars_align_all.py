"""Step M1: place every released STARS episode (train + val) in its SCAND bag by odometry.

Same method as `align.match_robot_rows` (verified on the pilot: STARS robot rows are exact /odom samples), applied to the full
odom of each bag from the bulk extraction. Nothing is chosen with labels. An episode is `unique` only when the best start has
residual < 1 mm and the best competing start (>= 30 samples away) is worse than 1 cm; otherwise it is `ambiguous` (straight or
stationary motion has several equal fits) and is quarantined for person matching.

Output: datasets/scand_stars_aligned/v1_match/episode_alignment.parquet

Usage: python -m scand_hst.stars_align_all [--workers 32]
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from .align import match_robot_rows, row_odom_indices

WS = Path(__file__).resolve().parents[3]
STARS = WS / "datasets/stars_release/dataset_split"
BULK = WS / "datasets/scand_stars_aligned/v1_bulk"
OUT = WS / "datasets/scand_stars_aligned/v1_match"


def load_odom(rec):
    """Bulk odom (t_ns, x, y, yaw) in the 5-column layout `align` expects: [t, 0, x, y, yaw]."""
    o = np.load(BULK / f"rec{rec}/odom.npz")["odom"]
    return np.c_[o[:, 0], np.zeros(len(o)), o[:, 1], o[:, 2], o[:, 3]]


def episodes():
    out = []
    for split in ("train", "val"):
        for p in sorted((STARS / split / "ssub").glob("*/episode_*.json")):
            out.append((split, p))
    return out


def work(args):
    rec, items = args
    odom = load_odom(rec)
    rows = []
    for split, path in items:
        ep = json.loads(Path(path).read_text())
        r = np.array(ep["robot_trajectory"])[:, 1:]
        c = match_robot_rows(r, odom)
        best, second = c[0], (c[1] if len(c) > 1 else None)
        idx, err, terr = row_odom_indices(r, odom, best["start_odom_idx"])
        unique = best["mean_resid_m"] < 1e-3 and (second is None or second["mean_resid_m"] > 1e-2)
        rows.append({
            "episode": ep["episode_name"], "split": split, "recording": rec, "scene": ep["scene"],
            "status": "unique" if unique else "ambiguous",
            "start_odom_idx": best["start_odom_idx"], "resid_m": best["mean_resid_m"], "max_resid_m": best["max_resid_m"],
            "runner_up_resid_m": None if second is None else second["mean_resid_m"],
            "runner_up_start": None if second is None else second["start_odom_idx"],
            "xy_err_m": err, "theta_err_rad": terr,
            "row_odom_idx": json.dumps(idx), "row_t_ns": json.dumps([int(odom[i, 0]) for i in idx]),
            "duration_s": float((odom[idx[-1], 0] - odom[idx[0], 0]) / 1e9),
            "n_people": len(ep["people_trajectories"]),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    by = {}
    for split, p in episodes():
        by.setdefault(int(p.parent.name.split("_")[0]), []).append((split, str(p)))
    jobs = sorted(by.items(), key=lambda kv: -len(kv[1]))
    with Pool(a.workers) as pool:
        res = [r for chunk in pool.imap_unordered(work, jobs) for r in chunk]
    df = pd.DataFrame(res).sort_values(["recording", "episode"]).reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "episode_alignment.parquet")
    print(len(df), "episodes;", df.status.value_counts().to_dict())
    print(df.groupby("split").status.value_counts().to_dict())
    print("duration_s median", df.duration_s.median(), "min", df.duration_s.min(), "max", df.duration_s.max())


if __name__ == "__main__":
    main()
