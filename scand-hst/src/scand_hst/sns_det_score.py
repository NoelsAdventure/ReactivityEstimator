"""Score detector boxes against the stored SNS boxes (all 2,683 boxes of the 399 surveyed people, no exclusions).
Per frame and per IoU threshold t: drop every (pred, ref) pair with IoU < t, then pick the one-to-one assignment that MAXIMISES THE NUMBER of recovered refs, total IoU breaking ties
(Hungarian on weight BIG+IoU for allowed pairs, 0 otherwise; BIG=10 exceeds any total IoU gain). Native thresholds: vitdet/maskrcnn keep score > 0.8 (PHALP low_th_c on top of the detector's 0.5), yolo conf >= 0.25 (as bulk.py).
Sensitivity: every model at score >= 0.5 (yolo 0.25 -> 0.5), and PHALP models at their raw 0.5.
Tie rule: compare the top two on recording-level paired differences at IoU 0.75 (bootstrap over recordings, 10000 draws, seed 0); inconclusive when the 95% interval contains 0.
Usage: python -m scand_hst.sns_det_score -> reports/sns_det/score.json, score.md"""
import json, sys
from collections import defaultdict
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
from .sns_det_refs import OUT

SFX = "_bag" if "--bag" in sys.argv else ""
IOUS = (0.5, 0.75, 0.95); MODELS = ("vitdet", "maskrcnn", "yolo"); NATIVE = {"vitdet": 0.8, "maskrcnn": 0.8, "yolo": 0.25}; BIG = 10.0


def iou_mat(a, b):
    if len(a) == 0 or len(b) == 0: return np.zeros((len(a), len(b)))
    x0 = np.maximum(a[:, None, 0], b[None, :, 0]); y0 = np.maximum(a[:, None, 1], b[None, :, 1]); x1 = np.minimum(a[:, None, 2], b[None, :, 2]); y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None); aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]); return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def assign(M, t):
    """boolean [n_ref] recovered, given IoU matrix M [n_pred, n_ref]."""
    rec = np.zeros(M.shape[1], bool)
    if M.size == 0: return rec
    W = np.where(M >= t, BIG + M, 0.0); r, c = linear_sum_assignment(-W)
    for i, j in zip(r, c):
        if M[i, j] >= t: rec[j] = True
    return rec


def run(model, refs, thr):
    P = pd.read_csv(OUT / f"pred_{model}{SFX}.csv"); P = P[P.score >= thr] if model == "yolo" else P[P.score > thr] if thr >= 0.8 else P[P.score >= thr]
    pg = {k: g[["x0", "y0", "x1", "y1"]].values for k, g in P.groupby(["clip", "step"])}; out = {t: np.zeros(len(refs), bool) for t in IOUS}
    for k, g in refs.groupby(["clip", "step"]):
        pb = pg.get(k, np.zeros((0, 4))); M = iou_mat(pb, g[["x0", "y0", "x1", "y1"]].values)
        for t in IOUS: out[t][g.index.values] = assign(M, t)
    return out


def summarize(refs, rec_mask):
    r = {}
    for t, m in rec_mask.items():
        d = refs.assign(m=m); per = d.groupby(["clip", "person"]).m.sum(); r[str(t)] = dict(recovered=int(m.sum()), total=len(m), frac=float(m.mean()), people_ge5=int((per >= 5).sum()), people=int(len(per)), people_ge1=int((per >= 1).sum()))
    return r


if __name__ == "__main__":
    refs = pd.read_csv(OUT / "refs.csv"); refs = refs[refs.valid == 1].reset_index(drop=True); refs["rec"] = refs["clip"].str.split("_").str[0].astype(int)
    res = {"n_refs": len(refs), "n_people": int(refs.groupby(["clip", "person"]).ngroups), "n_clips": int(refs["clip"].nunique()), "n_recordings": int(refs.rec.nunique())}; masks = {}
    for tag, thrs in (("native", NATIVE), ("score0.5", {m: 0.5 for m in MODELS}), ("raw_detector_thresh", {"vitdet": 0.5, "maskrcnn": 0.5, "yolo": 0.25})):
        res[tag] = {}
        for m in MODELS:
            mk = run(m, refs, thrs[m]); masks[(tag, m)] = mk; res[tag][m] = summarize(refs, mk); res[tag][m]["threshold"] = thrs[m]
    # recording consistency at IoU 0.75, native
    rng = np.random.default_rng(0); top = sorted(MODELS, key=lambda m: -res["native"][m]["0.75"]["frac"]); a, b = top[0], top[1]
    per = refs.assign(a=masks[("native", a)][0.75], b=masks[("native", b)][0.75]).groupby("rec").agg(n=("a", "size"), a=("a", "mean"), b=("b", "mean")); per["diff"] = per.a - per.b
    wd = float((per.a * per.n).sum() / per.n.sum() - (per.b * per.n).sum() / per.n.sum()); recs = per.index.values; bs = []
    for _ in range(10000):
        s = rng.choice(len(recs), len(recs)); p = per.iloc[s]; bs.append(float((p.a * p.n).sum() / p.n.sum() - (p.b * p.n).sum() / p.n.sum()))
    lo, hi = np.percentile(bs, [2.5, 97.5]); res["consistency"] = dict(top_two=[a, b], pooled_diff=wd, boot95=[float(lo), float(hi)], recordings_a_better=int((per["diff"] > 0).sum()), recordings_b_better=int((per["diff"] < 0).sum()), recordings_equal=int((per["diff"] == 0).sum()), n_recordings=len(per), verdict=("inconclusive" if lo <= 0 <= hi else f"{a} better"))
    per.to_csv(OUT / f"per_recording_0p75{SFX}.csv"); (OUT / f"score{SFX}.json").write_text(json.dumps(res, indent=1))
    L = []
    for tag in ("native", "score0.5", "raw_detector_thresh"):
        L += [f"### {tag}", "| model | thr | IoU>=0.50 | IoU>=0.75 | IoU>=0.95 | people >=5 matched (0.50/0.75/0.95) |", "|---|---|---|---|---|---|"]
        for m in MODELS:
            r = res[tag][m]; L.append(f"| {m} | {r['threshold']} | " + " | ".join(f"{r[str(t)]['recovered']}/{r[str(t)]['total']} = {r[str(t)]['frac']:.3f}" for t in IOUS) + " | " + " / ".join(str(r[str(t)]["people_ge5"]) for t in IOUS) + " |")
        L.append("")
    L.append(json.dumps(res["consistency"])); (OUT / f"score{SFX}.md").write_text("\n".join(L)); print("\n".join(L)); print(per.round(3).to_string())
