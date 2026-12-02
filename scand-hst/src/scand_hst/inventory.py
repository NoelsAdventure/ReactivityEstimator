"""Stage 1.1: inventory STARS releases and SNS labels; check counts and provenance.

Usage: python -m scand_hst.inventory [--out reports/dataset_inventory.json]
Read-only on inputs. Class order is fixed (CLASSES) and never sorted lexicographically.
"""

import argparse
import collections
import hashlib
import json
import re
from pathlib import Path

import h5py

WS = Path(__file__).resolve().parents[3]
STARS = WS / "datasets" / "stars_release"
SNS = WS / "datasets" / "socialnav_sub" / "data"
CLASSES = ["avoid", "follow", "overtake", "yield", "not_consider"]
REFERENCE = {  # plan reference counts (Pedestrian-episode targets)
    "train": [1044, 803, 37, 19, 9282],
    "val": [376, 311, 14, 5, 3340],
}
SNS_QUESTIONS = ["robot_action", "person_action"]
SNS_ANSWER_TO_CLASS = {  # SNS answer string -> STARS class
    "avoiding": "avoid",
    "following": "follow",
    "overtaking": "overtake",
    "yielding to": "yield",
    "not considering": "not_consider",
}


def vote_vector(answers, probs):
    """Variable-length SNS (answers, probabilities) -> 5-vector in CLASSES order."""
    vec = [0.0] * len(CLASSES)
    for a, p in zip(answers, probs):
        vec[CLASSES.index(SNS_ANSWER_TO_CLASS[a])] += p
    return tuple(round(x, 4) for x in vec)


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def numeric_key(name):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def parse_scene(name):
    """'67_Spot_0' / '67_Spot_0_200' -> (recording, robot, segment, start or None)."""
    parts = name.split("_")
    return {
        "recording": int(parts[0]),
        "robot": parts[1],
        "segment": int(parts[2]),
        "start": int(parts[3]) if len(parts) > 3 else None,
    }


def stars_json_inventory(split):
    root = STARS / "dataset_split" / split / "ssub"
    counts = collections.Counter()
    episodes, soft = [], 0
    recordings = set()
    for scene in sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: numeric_key(p.name)):
        recordings.add(parse_scene(scene.name)["recording"])
        for ep in sorted(scene.glob("episode_*.json"), key=lambda p: numeric_key(p.name)):
            d = json.loads(ep.read_text())
            n_rows = len(d["robot_trajectory"])
            assert n_rows == 20, (ep, n_rows)
            for pid, label in d["people_action_labels"].items():
                counts[label] += 1
                probs = d["people_action_probabilities"][pid]
                if max(probs.values()) < 1.0:
                    soft += 1
            episodes.append(d["episode_name"])
    return {
        "n_scenes": len({e.rsplit("_", 1)[0] for e in episodes}),
        "n_episodes": len(episodes),
        "n_targets": sum(counts.values()),
        "label_counts": [counts.get(c, 0) for c in CLASSES],
        "unknown_labels": sorted(set(counts) - set(CLASSES)),
        "n_soft_targets": soft,
        "recordings": sorted(recordings),
    }


def h5_inventory(path):
    with h5py.File(path, "r") as f:
        keys = list(f.keys())
        info = {"n_groups": len(keys), "sha256": sha256(path)}
        scenes = {f[k].attrs.get("scene") for k in keys}
        info["n_scenes"] = len({s.decode() if isinstance(s, bytes) else s for s in scenes if s is not None})
        g = f[keys[0]]
        info["example_group"] = keys[0]
        info["datasets"] = {k: list(g[k].shape) for k in g}
        return info


def sns_inventory():
    clips = sorted((SNS / "front_view").iterdir(), key=lambda p: numeric_key(p.name))
    clips = [c for c in clips if c.is_dir()]
    counts = {q: collections.Counter() for q in SNS_QUESTIONS}
    recs = set()
    for c in clips:
        recs.add(parse_scene(c.name)["recording"])
        ans = json.loads((SNS / "human_labels" / c.name / "common_answers.json").read_text())
        for q in SNS_QUESTIONS:
            for k, v in ans.items():
                if re.fullmatch(rf"q_{q}_p\d+", k):
                    counts[q][v[0] if isinstance(v, list) else v] += 1
    return {
        "n_clips": len(clips),
        "recordings": sorted(recs),
        "scenes": sorted({c.name.rsplit("_", 1)[0] for c in clips}, key=numeric_key),
        "label_counts": {q: dict(c) for q, c in counts.items()},
    }


def eval_scene_mismatch():
    """Reproduce the legacy-eval audit: compare stored scene to SNS clip whose votes match."""
    path = STARS / "social_nav_eval_combined.h5"
    sns_votes = {}
    for c in (SNS / "front_view").iterdir():
        if not c.is_dir():
            continue
        ans = json.loads((SNS / "human_labels" / c.name / "common_answers.json").read_text())
        votes = []
        for k, v in ans.items():
            if re.fullmatch(r"q_robot_action_p\d+", k):
                votes.append(vote_vector(v, ans[k + "_probabilities"]))
        sns_votes[c.name] = collections.Counter(votes)
    out = []
    with h5py.File(path, "r") as f:
        for i in range(len(f)):
            g = f[f"sample_{i}"]
            scene = g.attrs["scene"]
            scene = scene.decode() if isinstance(scene, bytes) else scene
            probs = g["action_probs"][:]
            stored = collections.Counter(
                tuple(round(float(x), 4) for x in row) for row in probs[1:]
            )  # row 0 is the robot node
            matches = [n for n, v in sns_votes.items() if not (stored - v)]
            out.append({
                "sample": i,
                "stored_scene": scene,
                "matching_clips": matches,
                "scene_consistent": any(m.startswith(scene + "_") for m in matches) if matches else None,
            })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(WS / "scand-hst" / "reports" / "dataset_inventory.json"))
    args = ap.parse_args()

    inv = {"class_order": CLASSES, "stars_json": {}, "reference_check": {}}
    for split in ("train", "val"):
        inv["stars_json"][split] = stars_json_inventory(split)
        got, ref = inv["stars_json"][split]["label_counts"], REFERENCE[split]
        inv["reference_check"][split] = {"got": got, "reference": ref, "match": got == ref}
    tr = set(inv["stars_json"]["train"]["recordings"])
    va = set(inv["stars_json"]["val"]["recordings"])
    inv["recording_overlap_train_val"] = sorted(tr & va)
    inv["h5"] = {n: h5_inventory(STARS / n) for n in (
        "social_nav_v3.h5", "socialnav_human_oracle_v3.h5", "social_nav_eval_combined.h5", "combined_v1.h5")}
    inv["sns"] = sns_inventory()
    inv["sns_vs_stars_recording_overlap"] = sorted(set(inv["sns"]["recordings"]) & (tr | va))
    inv["legacy_eval_scene_audit"] = eval_scene_mismatch()
    inv["legacy_eval_scene_audit_summary"] = {
        "n_samples": len(inv["legacy_eval_scene_audit"]),
        "n_inconsistent": sum(1 for r in inv["legacy_eval_scene_audit"] if r["scene_consistent"] is False),
        "n_no_match": sum(1 for r in inv["legacy_eval_scene_audit"] if r["scene_consistent"] is None),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(inv, indent=1))
    print(json.dumps({k: inv[k] for k in ("reference_check", "recording_overlap_train_val",
                                          "sns_vs_stars_recording_overlap",
                                          "legacy_eval_scene_audit_summary")}, indent=1))


if __name__ == "__main__":
    main()
