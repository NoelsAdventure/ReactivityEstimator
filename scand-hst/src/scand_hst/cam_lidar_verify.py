"""Visual check of camera-LiDAR pairs: random paired tracks (stratified over recordings), the middle paired frame of each; white = YOLO box (track id), orange = projected person box of the paired LiDAR detection (track id), cyan = other LiDAR detections of that scan.
Usage: python -m scand_hst.cam_lidar_verify [N=24] -> reports/cam_lidar/verify_<k>.jpg (4x3 montages)"""
import sys
import cv2, numpy as np, pandas as pd
from . import match_core as mc, unify_assoc as A
from .match_video import load_images
from .unify_review_set import proj_box
from .cam_lidar_pair import OUTD

OUT = A.REP / "cam_lidar"


def main(n=24):
    OUT.mkdir(exist_ok=True); rng = np.random.default_rng(1); cal = A.calibration_refit(); recs = sorted(int(p.name[3:]) for p in OUTD.glob("rec*") if (p / "pairs.parquet").exists()); picks = []
    for rec in rng.permutation(recs):
        p = pd.read_parquet(OUTD / f"rec{rec}/pairs.parquet")
        if len(p): picks.append((int(rec), p.iloc[int(rng.integers(len(p)))]))
        if len(picks) >= n: break
    tiles = []
    for rec, r in picks:
        fm = pd.read_parquet(OUTD / f"rec{rec}/frame_matches.parquet"); m = fm[(fm.cam_track == r.cam_track) & (fm.lidar_track == r.lidar_track)].sort_values("t_ns"); row = m.iloc[len(m) // 2]
        cam = pd.read_parquet(A.BULK / f"rec{rec}/camera_people.parquet"); c = cam.iloc[int(row.cam_row)]; tq = int(m.t_ns.iloc[len(m) // 2]); imgs = load_images(rec, tq - 1_000_000, tq + 1_000_000)
        if not imgs: continue
        im = cv2.imdecode(list(imgs.values())[0], 1)
        det = pd.read_parquet(A.BULK / f"rec{rec}/lidar_det.parquet"); s = det[det.scan == det.scan.iloc[(det.t_ns - tq).abs().argmin()]]; s = s[s.score >= 0.3]; xr, yr = A.to_robot(rec, tq, s.ox.values, s.oy.values)
        for a, b in zip(xr, yr):
            pb = proj_box(cal, float(a), float(b))
            if pb: cv2.rectangle(im, (int(pb[0]), int(pb[1])), (int(pb[2]), int(pb[3])), (255, 255, 0), 1)
        pb = proj_box(cal, float(row.lid_xr), float(row.lid_yr))
        if pb: cv2.rectangle(im, (int(pb[0]), int(pb[1])), (int(pb[2]), int(pb[3])), (0, 140, 255), 4)
        cv2.rectangle(im, (int(c.x0), int(c.y0)), (int(c.x1), int(c.y1)), (255, 255, 255), 3)
        cv2.putText(im, f"rec{rec} cam{int(r.cam_track)}~lid{int(r.lidar_track)} n={int(r.n_match)} IoU {row.iou:.2f} range {np.hypot(row.lid_xr, row.lid_yr):.1f}m", (10, 36), 0, 1.0, (0, 255, 255), 3); tiles.append(cv2.resize(im, (640, 360)))
    for k in range(0, len(tiles), 6):
        t = tiles[k:k + 6]; t += [np.zeros_like(tiles[0])] * (6 - len(t)); cv2.imwrite(str(OUT / f"verify_{k // 6}.jpg"), np.vstack([np.hstack(t[i:i + 2]) for i in range(0, 6, 2)]))
    print("tiles", len(tiles))


if __name__ == "__main__": main(int(sys.argv[1]) if len(sys.argv) > 1 else 24)
