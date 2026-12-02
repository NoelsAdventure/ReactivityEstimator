"""ViTDet-H (PHALP detector, score > 0.8, run on the pixel-matched bag frames: reports/sns_det/pred_vitdet_bag.csv) boxes matched one-to-one to the 2,683 SNS person-frames (max number of pairs with IoU >= 0.75, total IoU breaking ties; sns_det_score.assign logic).
Output reports/sns_det/refs_vitdet.csv: same rows/columns as refs.csv, x0..y1 replaced by the matched ViTDet-H box, column box_src = vitdet | sns_fallback (no ViTDet box at IoU >= 0.75: the SNS box is kept so row order stays aligned; those rows are excluded from comparisons).
Usage: python -m scand_hst.pose_vitdet_boxes"""
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
from .sns_det_score import iou_mat, BIG
from .sns_det_refs import OUT

refs = pd.read_csv(OUT / "refs.csv"); P = pd.read_csv(OUT / "pred_vitdet_bag.csv"); P = P[P.score > 0.8]; pg = {k: g[["x0", "y0", "x1", "y1"]].values for k, g in P.groupby(["clip", "step"])}
out = refs.copy(); out["box_src"] = "sns_fallback"; shift = []
for (clip, step), g in refs.groupby(["clip", "step"]):
    pb = pg.get((clip, step), np.zeros((0, 4))); rb = g[["x0", "y0", "x1", "y1"]].values; M = iou_mat(pb, rb)
    if M.size == 0: continue
    W = np.where(M >= 0.75, BIG + M, 0.0); r, c = linear_sum_assignment(-W)
    for i, j in zip(r, c):
        if M[i, j] >= 0.75: ix = g.index[j]; out.loc[ix, ["x0", "y0", "x1", "y1"]] = pb[i]; out.loc[ix, "box_src"] = "vitdet"; shift.append(float(np.abs(pb[i] - rb[j]).max()))
out.to_csv(OUT / "refs_vitdet.csv", index=False); print(out.box_src.value_counts().to_dict(), "max corner shift px: median", round(float(np.median(shift)), 2), "p90", round(float(np.percentile(shift, 90)), 2))
