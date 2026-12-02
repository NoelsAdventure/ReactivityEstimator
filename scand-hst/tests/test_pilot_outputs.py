"""Checks on the built pilot dataset (skipped if it has not been built)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

OUT = Path(__file__).resolve().parents[2] / "datasets" / "scand_stars_aligned" / "v0_pilot"
CLASSES = ["avoid", "follow", "overtake", "yield", "not_consider"]
pytestmark = pytest.mark.skipif(not (OUT / "labels.jsonl").exists(), reason="pilot not built")


def _labels():
    return [json.loads(l) for l in open(OUT / "labels.jsonl")]


def test_release_label_counts_match_reference():
    ref = {"train": [1044, 803, 37, 19, 9282], "val": [376, 311, 14, 5, 3340]}
    for split, want in ref.items():
        got = [sum(1 for r in _labels() if r["split"] == split and r["stars_released_action"] == c) for c in CLASSES]
        assert got == want


def test_sns_instances_and_direction_fields_are_not_conflated():
    sns = [r for r in _labels() if r["split"] == "sns_benchmark"]
    assert len(sns) == 399
    assert all(r["stars_released_action"] is None for r in sns)  # legacy eval link is unreliable
    assert all(r["stars_released_direction"].startswith("unresolved") for r in _labels())
    stars = [r for r in _labels() if r["split"] != "sns_benchmark"]
    assert all(r["robot_to_person_action"] is None and r["person_to_robot_action"] is None for r in stars)


def test_soft_targets_preserved():
    soft = [r for r in _labels() if r["stars_released_is_soft"]]
    assert (sum(r["split"] == "train" for r in soft), sum(r["split"] == "val" for r in soft)) == (44, 5)


def test_episode_ids_unique_and_aligned_times_monotonic():
    ep = pd.read_parquet(OUT / "episodes.parquet")
    assert ep.episode_id.is_unique
    for ns in ep.row_bag_ns.dropna():
        assert np.all(np.diff(np.array(ns)) > 0)


def test_feature_masks_agree_with_nans():
    for f in (OUT / "features").glob("*.npz"):
        z = np.load(f)
        tp, pd_, hv = z["track_present"], z["pose_detected"], z["head_valid"]
        assert not (pd_ & ~tp).any() and not (hv & ~pd_).any()
        fv, eo, bv = z["face_visible"], z["head_ear_only_valid"], z["body_valid"]
        assert not (hv & ~(fv & eo)).any() and not (hv != (fv & eo)).any()  # head_valid is exactly ears AND face
        assert not (bv & ~pd_).any()
        assert np.isnan(z["body_yaw_camera"][~bv]).all() and np.isfinite(z["body_yaw_camera"][bv]).all()
        assert np.isnan(z["box"][~tp]).all() and np.isnan(z["kp2d"][~pd_]).all()
        assert not np.isnan(z["kp2d"][pd_]).any()
        assert np.isnan(z["head_yaw_camera"][~hv]).all() and np.isfinite(z["head_yaw_camera"][hv]).all()
        assert (np.abs(z["head_yaw_camera"][hv]) < 4 * np.pi).all()


def test_person_frame_alignment_flags_ambiguity_not_dropped():
    df = pd.read_parquet(OUT / "person_frame_alignment.parquet")
    assert set(df.association_status) <= {"candidate", "ambiguous", "not_visible", "released_track_id"}
    assert (df.episode_id == "67_Spot_0_200").any() and (df.association_status == "ambiguous").any()


def test_every_stars_association_awaits_review():
    df = pd.read_parquet(OUT / "person_frame_alignment.parquet")
    st = df[df.association_status != "released_track_id"]
    assert (st.review_status == "pending_user_review").all()
