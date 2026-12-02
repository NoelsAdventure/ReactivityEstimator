"""Stage 1.4: recording-grouped split for STARS SNS episodes, plus an audit of the release split's recording overlap.

The release split (scene-level) stays untouched for the direct reproduction. The grouped split keeps every episode of a
recording on one side. Recordings are ordered by sha256(recording id) (deterministic, label-blind) and moved to
validation until the release validation share of episodes is reached; class support is reported afterwards, not tuned.
Output: <out>/splits.parquet (episode_id, recording_id, release_split, grouped_split) and reports/split_audit.json
"""

import hashlib
import json
from pathlib import Path

import pandas as pd

from .inventory import CLASSES, parse_scene

WS = Path(__file__).resolve().parents[3]


def build_splits(out, rep, episodes_df, labels):
    ep = episodes_df[episodes_df.dataset == "stars_ssub"][["episode_id", "scene_id", "recording_id", "segment_id", "split"]].copy()
    ep = ep.rename(columns={"split": "release_split"})
    counts = ep.groupby("recording_id").size()
    release_val_share = float((ep.release_split == "val").mean())
    order = sorted(counts.index, key=lambda r: hashlib.sha256(str(int(r)).encode()).hexdigest())
    val_recs, n_val = set(), 0
    for r in order:
        if n_val >= release_val_share * len(ep):
            break
        val_recs.add(int(r))
        n_val += int(counts[r])
    ep["grouped_split"] = ["val" if int(r) in val_recs else "train" for r in ep.recording_id]

    lab = pd.DataFrame([{"episode_id": l["episode_id"], "cls": l["stars_released_action"]} for l in labels if l["stars_released_action"]])
    lab = lab.merge(ep[["episode_id", "release_split", "grouped_split"]], on="episode_id")
    support = {s: {c: int(((lab[s] == v) & (lab.cls == c)).sum()) for c in CLASSES}
               for s, v in (("release_split", "train"), ("release_split", "val"), ("grouped_split", "train"), ("grouped_split", "val"))
               for s in [f"{s}:{v}"]} if False else {}
    for col in ("release_split", "grouped_split"):
        for v in ("train", "val"):
            support[f"{col}:{v}"] = {c: int(((lab[col] == v) & (lab.cls == c)).sum()) for c in CLASSES}

    shared = sorted(set(ep[ep.release_split == "train"].recording_id) & set(ep[ep.release_split == "val"].recording_id))
    gaps = {}
    for r in shared:
        tk = sorted(set(ep[(ep.recording_id == r) & (ep.release_split == "train")].segment_id))
        vk = sorted(set(ep[(ep.recording_id == r) & (ep.release_split == "val")].segment_id))
        gaps[int(r)] = {"train_segments": [int(x) for x in tk], "val_segments": [int(x) for x in vk],
                        "min_segment_gap": int(min(abs(a - b) for a in tk for b in vk)),
                        "n_train_episodes": int(((ep.recording_id == r) & (ep.release_split == "train")).sum()),
                        "n_val_episodes": int(((ep.recording_id == r) & (ep.release_split == "val")).sum())}
    audit = {
        "release_split": {"recordings_shared_train_val": [int(r) for r in shared],
                          "episodes_in_shared_recordings": int(ep.recording_id.isin(shared).sum()),
                          "share_of_val_episodes_in_shared_recordings": float(((ep.release_split == "val") & ep.recording_id.isin(shared)).sum() / (ep.release_split == "val").sum()),
                          "per_recording": gaps,
                          "note": "scenes (recording_robot_segment) are disjoint; segments of the same recording are not"},
        "grouped_split": {"n_val_recordings": len(val_recs), "val_recordings": sorted(val_recs),
                          "n_train_episodes": int((ep.grouped_split == "train").sum()), "n_val_episodes": int((ep.grouped_split == "val").sum()),
                          "recordings_shared": 0},
        "class_support": support,
    }
    assert not (set(ep[ep.grouped_split == "train"].recording_id) & set(ep[ep.grouped_split == "val"].recording_id))
    ep.sort_values("episode_id").to_parquet(Path(out) / "splits.parquet", index=False)
    (Path(rep) / "split_audit.json").write_text(json.dumps(audit, indent=1, sort_keys=True))
    return audit
