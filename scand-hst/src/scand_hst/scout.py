"""Rank STARS episodes of cached recordings by how long their people stay inside the front camera view (estimated model).
Selection uses only geometry and the robot path, never labels. Usage: python -m scand_hst.scout"""
import json

import numpy as np

from .align import STARS, align_stars_episode, load_cache
from .associate import IMG_H, IMG_W, MARGIN, MIN_X, person_in_frame, project


def scout(recs=(24, 25, 67, 101, 106)):
    out = []
    for split in ("train", "val"):
        for sd in sorted((STARS / split / "ssub").iterdir()):
            if int(sd.name.split("_")[0]) not in recs:
                continue
            for p in sorted(sd.glob("episode_*.json")):
                ep = json.loads(p.read_text())
                if not ep["people_trajectories"]:
                    continue
                try:
                    al = align_stars_episode(p)
                    if not al["unique"]:
                        continue
                    odom, _ = load_cache(al["recording"])
                except Exception as e:
                    continue
                rows_t = odom[al["odom_idx"], 0]
                ts = np.linspace(rows_t[0], rows_t[-1], 40)
                vis = {pid: 0 for pid in ep["people_trajectories"]}
                for t in ts:
                    for pid, (x, y) in person_in_frame(ep, al, odom, t).items():
                        if x > MIN_X:
                            u, v = project(x, y)
                            vis[pid] += int((-MARGIN <= u <= IMG_W + MARGIN) and (0 <= v <= IMG_H + 3 * MARGIN))
                out.append({"split": split, "scene": sd.name, "episode": ep["episode_name"], "frame_idx": ep["frame_idx"],
                            "vis40": vis, "labels": ep["people_action_labels"]})
    return out


if __name__ == "__main__":
    r = scout()
    json.dump(r, open("reports/scout_candidates.json", "w"), indent=1)
    print(len(r), "episodes with people in cached recordings")
    r.sort(key=lambda e: -sorted(e["vis40"].values())[-1])
    for e in r[:25]:
        print(e["split"], e["episode"], e["vis40"], e["labels"])
