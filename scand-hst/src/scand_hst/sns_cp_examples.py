"""Visual check of CenterPoint-only recoveries: frames missed by BOTH VoxelNeXt and CODa at 0.3 that CenterPoint-PointPillar pairs with a person at score >= THR.
white = SNS box (person p<id>); thick magenta = the CenterPoint detection paired with it (score shown); thin cyan = other CenterPoint detections >= THR; orange text = nearest VoxelNeXt / CODa candidate of ANY score near the paired position.
Usage: python -m scand_hst.sns_cp_examples [THR=0.3] [N=12] -> reports/cam_lidar/coda/cp_gain_<k>.jpg montages"""
import sys
import cv2, numpy as np, pandas as pd
from . import match_core as mc, unify_assoc as A
from .unify_review_set import proj_box
from .lidar_det_compare import pair, REP
from .sns_lidar_coverage import sns_boxes
from .sns_lidar_sweep import dets_for
from .sns_det_refs import OUT as DET


def main(thr=0.3, n=12):
    cal = A.calibration_refit(); refs = sns_boxes(); fr = pd.read_parquet(REP / "sns_sweep_frames.parquet"); J = ~(fr["vox_0.3"] | fr["coda_0.3"]); gain = fr[f"cp_{thr}"] & J
    idx = np.where(gain.values)[0]; rng = np.random.default_rng(5); pick = sorted(rng.choice(idx, min(n, len(idx)), replace=False)); store = {}; tiles = []; meta = []
    for i in pick:
        r = refs.iloc[i]; clip = r["clip"]; rec = int(clip.split("_")[0]); g = refs[refs["clip"] == clip]; d = dets_for("cp", clip, rec, g, store); d = d[d.score >= thr].reset_index(drop=True); p = pair(rec, g, d, cal); q = p[p.cam_row == r.cam_row].iloc[0]; det = d.loc[int(q.det_idx)]
        im = cv2.imread(str(DET / "bagframes" / clip / f"{int(r.step)}.jpg")); t = int(r.t_ns)
        for dd in d[(d.t_ns == det.t_ns)].itertuples():
            xr, yr = A.to_robot(rec, int(dd.t_ns), np.array([dd.ox]), np.array([dd.oy])); pb = proj_box(cal, float(xr[0]), float(yr[0]))
            if pb: cv2.rectangle(im, (int(pb[0]), int(pb[1])), (int(pb[2]), int(pb[3])), (255, 255, 0), 1)
        xr, yr = A.to_robot(rec, int(det.t_ns), np.array([det.ox]), np.array([det.oy])); pb = proj_box(cal, float(xr[0]), float(yr[0]))
        if pb: cv2.rectangle(im, (int(pb[0]), int(pb[1])), (int(pb[2]), int(pb[3])), (255, 0, 255), 5)
        cv2.rectangle(im, (int(r.x0), int(r.y0)), (int(r.x1), int(r.y1)), (255, 255, 255), 3); txt = [f"{clip} p{int(r.person)} step {int(r.step)}: CenterPoint score {det.score:.2f}, range {np.hypot(xr[0], yr[0]):.1f} m, pairing IoU {q.iou:.2f}"]
        for name in ("vox", "coda"):
            dn = dets_for(name, clip, rec, g, store); dn = dn[(dn.t_ns - t).abs() <= 50e6]
            if len(dn):
                dn = dn[(dn.t_ns - t).abs() == (dn.t_ns - t).abs().min()]; xs, ys = A.to_robot(rec, int(dn.t_ns.iloc[0]), dn.ox.values, dn.oy.values); dist = np.hypot(xs - xr[0], ys - yr[0]); j = int(np.argmin(dist)); txt.append(f"{name}: nearest candidate {dist[j]:.1f} m, score {float(dn.score.iloc[j]):.2f}")
        for k, s in enumerate(txt): cv2.putText(im, s, (10, 36 + 36 * k), 0, 0.85, (0, 255, 255), 2)
        tiles.append(cv2.resize(im, (800, 450))); meta.append((clip, int(r.person), int(r.step)))
    for k in range(0, len(tiles), 6):
        t = tiles[k:k + 6]; t += [np.zeros_like(tiles[0])] * (6 - len(t)); cv2.imwrite(str(REP / f"cp_gain_{k // 6}.jpg"), np.vstack([np.hstack(t[j:j + 2]) for j in range(0, 6, 2)]))
    print(len(tiles), "tiles of", int(gain.sum()), "recovered; clips:", meta)


if __name__ == "__main__": main(float(sys.argv[1]) if len(sys.argv) > 1 else 0.3, int(sys.argv[2]) if len(sys.argv) > 2 else 12)
