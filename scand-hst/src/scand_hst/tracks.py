"""Step M2: per-recording track tables used for person matching.

lidar_tracks.parquet: VoxelNeXt pedestrian boxes with score >= LIDAR_SCORE, re-tracked in the odom frame
(`bulk.track_clusters`, gate 1.0 m, gap 8 scans). The tracking done inside lidar_det (score >= 0.1 pooled) is not used here.
Output: datasets/scand_stars_aligned/v1_bulk/rec<N>/lidar_tracks.parquet   (columns: scan, t_ns, trk, ox, oy, bx, by, score)

Usage: python -m scand_hst.tracks [--workers 32]
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from .bulk import track_clusters

BULK = Path(__file__).resolve().parents[3] / "datasets/scand_stars_aligned/v1_bulk"
LIDAR_SCORE, MAX_GAP, GATE = 0.3, 8, 1.0


def lidar_tracks(rec):
    d = BULK / f"rec{rec}"
    det = pd.read_parquet(d / "lidar_det.parquet", columns=["scan", "t_ns", "score", "bx", "by", "ox", "oy"])
    n = int(det.scan.max()) + 1
    tns = det.groupby("scan").t_ns.first().reindex(np.arange(n)).ffill().bfill().values
    det = det[det.score >= LIDAR_SCORE].sort_values("scan")
    grp = {s: g for s, g in det.groupby("scan")}
    rows = [list(zip(grp[s].ox, grp[s].oy)) if s in grp else [] for s in range(n)]
    ids = track_clusters(rows, tns, max_gap=MAX_GAP, gate=GATE)
    out = pd.concat([grp[s].assign(trk=ids[s]) for s in sorted(grp)], ignore_index=True)
    out.to_parquet(d / "lidar_tracks.parquet")
    return rec, len(out), out.trk.nunique()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    recs = sorted(int(p.name[3:]) for p in BULK.glob("rec*") if (p / "lidar_det.parquet").exists())
    with Pool(a.workers) as pool:
        res = pool.map(lidar_tracks, recs, chunksize=1)
    print(len(res), "recordings;", sum(r[1] for r in res), "boxes;", sum(r[2] for r in res), "tracks")


if __name__ == "__main__":
    main()
