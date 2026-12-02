"""Stage 1.1/1.4: HDF5 <-> JSON/person mapping, episodes manifest and labels manifest.

Outputs (deterministic; no timestamps are written):
  <out>/h5_json_mapping.json   per-episode agreement of social_nav_v3.h5 / oracle_v3.h5 with the JSON release
  <out>/episodes.parquet       one row per STARS SNS train/val episode and per SNS clip
  <out>/labels.jsonl           one row per (episode, person) target; released labels preserved verbatim
Direction fields stay unresolved where the release does not establish them.
"""

import hashlib
import json
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from .align import STARS, SNS, align_stars_episode
from .inventory import CLASSES, SNS_ANSWER_TO_CLASS, numeric_key, parse_scene, vote_vector

WS = Path(__file__).resolve().parents[3]
REL = WS / "datasets" / "stars_release"
LABEL_VERSION = "stars_release_2026-10-28"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def iter_stars_episodes():
    for split in ("train", "val"):
        root = STARS / split / "ssub"
        for scene in sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: numeric_key(p.name)):
            for ep in sorted(scene.glob("episode_*.json"), key=lambda p: numeric_key(p.name)):
                yield split, ep


def h5_json_mapping(path_h5, episodes):
    """Compare each JSON episode with the same-named group (names are episode names in these files)."""
    out = {}
    with h5py.File(path_h5, "r") as f:
        for split, ep_path, d in episodes:
            name = d["episode_name"]
            if name not in f:
                continue
            g = f[name]
            ids = [i.decode() for i in g["people_ids"][:]]
            j_ids = sorted(d["people_trajectories"], key=int)
            lab = g["action_label"][:]  # node 0 is the robot (-100)
            mism = {"ids": sorted(ids, key=int) != j_ids}
            if not mism["ids"]:
                pos = {pid: i for i, pid in enumerate(ids)}
                mism["labels"] = any(CLASSES[lab[1 + pos[p]]] != d["people_action_labels"][p] for p in j_ids)
                mism["trajectories"] = any(
                    not np.allclose(g["people_trajectories"][pos[p]], np.array(d["people_trajectories"][p])[:, 1:], atol=1e-4)
                    for p in j_ids)
                mism["robot"] = not np.allclose(g["robot_trajectory"][:], np.array(d["robot_trajectory"])[:, 1:], atol=1e-4)
            out[name] = {"split": split, "scene_attr": str(g.attrs["scene"]), "mismatch": mism}
    return out


def combined_scene_audit(episodes):
    """combined_v1.h5 keeps only a scene per graph. Check scene counts and release split membership."""
    idx = torch.load(REL / "split_indices_final.pt", weights_only=False)
    json_split = {}
    counts = {}
    for split, _, d in episodes:
        counts[d["scene"]] = counts.get(d["scene"], 0) + 1
        json_split.setdefault(d["scene"], set()).add(split)
    with h5py.File(REL / "combined_v1.h5", "r") as f:
        graphs = [(int(k.split("_")[1]), f[k].attrs["dataset"], f[k].attrs["scene"]) for k in f]
    ssub = {i: s for i, ds, s in graphs if ds == 1}
    h_counts = {}
    for s in ssub.values():
        h_counts[s] = h_counts.get(s, 0) + 1
    split_vs_json = {}
    for name, ids in idx.items():
        for i in ids:
            if i in ssub:
                key = (name, "/".join(sorted(json_split.get(ssub[i], {"unknown"}))))
                split_vs_json[f"{key[0]} -> json {key[1]}"] = split_vs_json.get(f"{key[0]} -> json {key[1]}", 0) + 1
    return {
        "n_graphs": len(graphs), "n_ssub_graphs": len(ssub),
        "scene_count_equal_json": sum(1 for s, n in counts.items() if h_counts.get(s) == n),
        "n_json_scenes": len(counts),
        "split_index_membership": split_vs_json,
        "status": "per-episode mapping unresolved: graphs carry only a scene attr, no episode name or person id",
    }


def build_manifests(out, aligned_episodes):
    """aligned_episodes: {episode_name: align dict}. Returns summary dict."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    eps = []
    for split, p in iter_stars_episodes():
        eps.append((split, p, json.loads(p.read_text())))

    mapping = {
        "social_nav_v3.h5": h5_json_mapping(REL / "social_nav_v3.h5", eps),
        "socialnav_human_oracle_v3.h5": h5_json_mapping(REL / "socialnav_human_oracle_v3.h5", eps),
    }
    summ = {}
    for n, m in mapping.items():
        bad = [k for k, v in m.items() if any(v["mismatch"].values())]
        summ[n] = {"n_matched_by_name": len(m), "n_with_any_mismatch": len(bad), "examples": bad[:5]}
    combined = combined_scene_audit(eps)
    (out / "h5_json_mapping.json").write_text(json.dumps(
        {"summary": summ, "combined_v1": combined, "per_episode": mapping}, indent=1, sort_keys=True))

    rows, labels = [], []
    for split, p, d in eps:
        name = d["episode_name"]
        sc = parse_scene(d["scene"])
        a = aligned_episodes.get(name)
        rows.append({
            "episode_id": name, "dataset": "stars_ssub", "scene_id": d["scene"], "recording_id": sc["recording"],
            "segment_id": sc["segment"], "start_frame_idx": d["frame_idx"], "split": split,
            "source_file": str(p.relative_to(WS)), "source_sha256": sha(p),
            "n_rows": len(d["robot_trajectory"]), "released_interpolated_flag": bool(d["interpolated"]),
            "camera_topic": "/image_raw/compressed" if a else None,
            "alignment_status": "odom_unique" if a and a["unique"] else ("odom_ambiguous" if a else "not_attempted"),
            "start_odom_idx": a["candidates"][0]["start_odom_idx"] if a else None,
            "runner_up_resid_m": a["candidates"][1]["mean_resid_m"] if a else None,
            "obs_start_bag_ns": int(a["row_bag_ns"][0]) if a else None,
            "obs_end_bag_ns": int(a["row_bag_ns"][-1]) if a else None,
            "obs_duration_s": a["duration_s"] if a else None,
            "row_bag_ns": [int(x) for x in a["row_bag_ns"]] if a else None,
            "resampling": ("none: rows are exact /odom samples, stride %s" % sorted(set(a["stride_samples"]))) if a
            else "unknown (not aligned)",
            "n_people": len(d["people_trajectories"]),
        })
        for pid in sorted(d["people_trajectories"], key=int):
            probs = d["people_action_probabilities"][pid]
            vec = [probs[c] for c in CLASSES]
            labels.append({
                "episode_id": name, "person_id": pid, "split": split,
                "stars_released_action": d["people_action_labels"][pid],
                "stars_released_probs": dict(zip(CLASSES, vec)),
                "stars_released_is_soft": max(vec) < 1.0,
                "stars_released_direction": "unresolved",
                "robot_to_person_action": None, "person_to_robot_action": None,
                "label_source": "stars_release dataset_split JSON people_action_labels",
                "label_policy": "released hard label verbatim; probs preserved separately",
                "label_version": LABEL_VERSION,
            })

    for clip_dir in sorted((SNS / "front_view").iterdir(), key=lambda p: numeric_key(p.name)):
        if not clip_dir.is_dir():
            continue
        name = clip_dir.name
        sc = parse_scene(name)
        ans = json.loads((SNS / "human_labels" / name / "common_answers.json").read_text())
        coords = json.loads((SNS / "prompts" / name / f"{name}_localized_obj_coords.json").read_text())
        rows.append({
            "episode_id": name, "dataset": "sns_clip", "scene_id": f"{sc['recording']}_{sc['robot']}_{sc['segment']}",
            "recording_id": sc["recording"], "segment_id": sc["segment"], "start_frame_idx": sc["start"],
            "split": "sns_benchmark", "source_file": str((SNS / "human_labels" / name / "common_answers.json").relative_to(WS)),
            "source_sha256": sha(SNS / "human_labels" / name / "common_answers.json"),
            "n_rows": 10, "released_interpolated_flag": None,
            "camera_topic": "/image_raw/compressed" if name in aligned_episodes else None,
            "alignment_status": ("odom_unique" if name in aligned_episodes else "not_attempted"),
            "start_odom_idx": aligned_episodes[name]["clip_odom_idx"][sc["start"]] if name in aligned_episodes else None,
            "runner_up_resid_m": None, "obs_start_bag_ns": None, "obs_end_bag_ns": None, "obs_duration_s": None,
            "row_bag_ns": None,
            "resampling": "none: released JPEGs are bag frames" if name in aligned_episodes else "unknown (not aligned)",
            "n_people": len(coords["tracking_id_to_annotated_label_id"]),
        })
        for tid, k in sorted(coords["tracking_id_to_annotated_label_id"].items(), key=lambda kv: kv[1]):
            def lab(q):
                key = f"q_{q}_p{k}"
                if key not in ans:
                    return None
                answers, probs = ans[key], ans[key + "_probabilities"]
                vec = vote_vector(answers, probs)
                top = [i for i, v in enumerate(vec) if v == max(vec)]
                return {"hard": CLASSES[top[0]] if len(top) == 1 else None,
                        "tied_classes": [CLASSES[i] for i in top] if len(top) > 1 else None,
                        "votes": dict(zip(CLASSES, vec)), "n_answers": ans.get(key + "_n_answers"), "question_key": key}
            labels.append({
                "episode_id": name, "person_id": str(k), "split": "sns_benchmark", "sns_track_id": tid,
                "stars_released_action": None, "stars_released_probs": None, "stars_released_is_soft": None,
                "stars_released_direction": "unresolved (legacy eval graph <-> clip link is unreliable, see audit)",
                "robot_to_person_action": lab("robot_action"), "person_to_robot_action": lab("person_action"),
                "label_source": "SocialNav-SUB human_labels common_answers.json",
                "label_policy": "hard = unique vote maximum; ties left null (tied_classes kept); votes preserved",
                "label_version": "sns_2026-10-28",
            })

    df = pd.DataFrame(rows)
    df["row_bag_ns"] = df["row_bag_ns"].apply(lambda v: None if v is None else list(v))
    df.to_parquet(out / "episodes.parquet", index=False)
    with open(out / "labels.jsonl", "w") as f:
        for r in labels:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    return {"n_episodes": len(rows), "n_targets": len(labels), "h5_json": summ, "combined_v1": combined}
