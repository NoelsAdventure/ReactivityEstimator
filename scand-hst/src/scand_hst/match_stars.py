"""Step M5: match every STARS person to SCAND camera and lidar tracks, with thresholds frozen on SocialNav-SUB.

Per aligned episode (`stars_align_all`, status unique): move each released person trajectory into the odom frame, score it
against all camera tracks and all lidar tracks of the recording, assign persons to tracks jointly (Hungarian, one track per
person), and test whether the camera and lidar choices point the same way (bearing agreement from the robot).

Status per person (thresholds measured on SNS in `validate_sns`, no STARS label involved):
  verified   camera assignment with cost <= 3.0 m, margin >= 0.3 m and camera/lidar bearing agreement >= 0.7
             (SNS precision 96.6%, recall of IoU-linked people 32.8%)
  probable   camera assignment with cost <= 3.0 m and agreement >= 0.5 (SNS precision 87.5%); not used for visual cues
  lidar_candidate  lidar assignment with cost <= 3.0 m and margin >= 0.3 m but no camera agreement. On SNS only about 60% of such
             lidar tracks point the same way as the IoU-verified camera track, so this is a weak lead, not an identity
  ambiguous  candidates exist but none of the above
  unmatched  no candidate track covers the window
  strong     (flag on verified) the image-space rule picks the same track independently: SNS precision 100% on 49 people (recall 18.5%)
  episode_ambiguous / episode_unaligned  the robot window itself is not unique

Released labels are copied through untouched. Output: datasets/scand_stars_aligned/v1_match/person_matches.parquet

Usage: python -m scand_hst.match_stars [--workers 32]
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from . import match_core as mc
from .stars_align_all import OUT, STARS

D_MAX, M_MIN, AGREE_VERIFIED, AGREE_PROBABLE = 3.0, 0.3, 0.7, 0.5
IMG_COST_MAX, IMG_MARGIN_MIN = 1.0, 0.3  # image-space rule, box widths (frozen on SNS)


def status_of(r):
    if r["camera_assigned"] is not None and r["camera_cost"] <= D_MAX and r.get("agree") is not None:
        if r["camera_margin"] >= M_MIN and r["agree"] >= AGREE_VERIFIED:
            return "verified"
        if r["agree"] >= AGREE_PROBABLE:
            return "probable"
    if r["lidar_assigned"] is not None and r["lidar_cost"] <= D_MAX and r["lidar_margin"] >= M_MIN:
        return "lidar_candidate"
    return "ambiguous" if (r["camera_n_cand"] or r["lidar_n_cand"]) else "unmatched"


def work(args):
    rec, eps = args
    out = []
    for e in eps:
        ep = json.loads((STARS / e["split"] / "ssub" / e["scene"] / f"episode_{e['episode'].rsplit('_', 1)[1]}.json").read_text())
        base = {"episode": e["episode"], "split": e["split"], "recording": rec}
        if e["status"] != "unique":
            for pid in ep["people_trajectories"]:
                out.append({**base, "person": pid, "status": "episode_ambiguous", "label": ep["people_action_labels"][pid]})
            continue
        tq = np.array(json.loads(e["row_t_ns"]), np.int64)
        cands, rows, info, img = {"camera": {}, "lidar": {}}, {}, {}, {}
        for pid, tr in ep["people_trajectories"].items():
            a = np.array(tr, float)
            keep = ~((np.abs(a[:, 1]) < 1e-9) & (np.abs(a[:, 2]) < 1e-9))
            if keep.sum() < mc.MIN_ROWS:
                continue
            pq = mc.stars_to_odom(rec, int(e["start_odom_idx"]), a[:, 1:3])
            rows[pid] = (tq[keep], pq[keep])
            info[pid] = int(keep.sum())
            for kind in cands:
                cands[kind][pid] = mc.score(rec, kind, tq[keep], pq[keep])
            img[pid] = mc.score_image(rec, tq[keep], pq[keep])
        asg = {k: mc.assign(cands[k]) for k in cands}
        asg_img = mc.assign(img, cost_cap=3.0, col="img_cost")
        for pid in ep["people_trajectories"]:
            r = {**base, "person": pid, "label": ep["people_action_labels"][pid],
                 "label_probs": json.dumps(ep["people_action_probabilities"][pid]), "n_rows_used": info.get(pid, 0)}
            if pid not in rows:
                r["status"] = "too_few_rows"
                out.append(r)
                continue
            for kind in cands:
                sc, a = cands[kind][pid], asg[kind][pid]
                r[f"{kind}_n_cand"] = len(sc)
                r[f"{kind}_assigned"] = a
                r[f"{kind}_margin"] = mc.margin(sc)
                r[f"{kind}_cost"] = float(sc[sc.track == a].median_d.iloc[0]) if a is not None else None
                r[f"{kind}_best_cost"] = float(sc.median_d.iloc[0]) if len(sc) else None
            if r["camera_assigned"] is not None and r["lidar_assigned"] is not None:
                r["agree"], r["agree_n"] = mc.bearing_agree(rec, "camera", r["camera_assigned"], "lidar", r["lidar_assigned"], rows[pid][0])
            ia = asg_img[pid]
            r["img_assigned"] = ia
            r["img_cost"] = float(img[pid][img[pid].track == ia].img_cost.iloc[0]) if ia is not None else None
            r["img_margin"] = mc.margin(img[pid], "img_cost")
            if ia is not None and r["lidar_assigned"] is not None:
                r["img_agree"], _ = mc.bearing_agree_img(rec, ia, r["lidar_assigned"], rows[pid][0])
            r["status"] = status_of(r)
            # strong: the position rule and the image rule independently choose the same camera track (SNS: 100% on 49 people)
            r["strong"] = bool(r["status"] == "verified" and ia == r["camera_assigned"] and r["img_cost"] is not None
                               and r["img_cost"] <= IMG_COST_MAX and r["img_margin"] >= IMG_MARGIN_MIN and (r.get("img_agree") or 0) >= AGREE_VERIFIED)
            out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    al = pd.read_parquet(OUT / "episode_alignment.parquet")
    jobs = [(int(rec), g.to_dict("records")) for rec, g in al.groupby("recording")]
    jobs.sort(key=lambda j: -len(j[1]))
    with Pool(a.workers) as pool:
        res = [r for chunk in pool.imap_unordered(work, jobs) for r in chunk]
    df = pd.DataFrame(res).sort_values(["recording", "episode", "person"]).reset_index(drop=True)
    df.to_parquet(OUT / "person_matches.parquet")
    print(len(df), "persons in", df.episode.nunique(), "episodes")
    print(df.status.value_counts().to_string())
    print("strong (verified by position and image rules):", int(df.get("strong", pd.Series(dtype=bool)).fillna(False).sum()))
    print(df.groupby(["split", "status"]).size().unstack(fill_value=0).to_string())
    print(df.groupby(["status", "label"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
