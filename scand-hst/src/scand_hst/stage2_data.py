"""Stage 2 data adapter: one architecture-independent store of every released STARS episode with its Stage 1 links.

Arrays are padded to the largest person count P; `person_valid` and `pos_valid` separate padding from natural missingness and
from a valid zero. Nothing is imputed. Skeletons are NaN wherever there is no verified link or no detection, so HST's
PreprocessLayer marks them missing; `skel_tier` says how trustworthy the link is (0 none, 1 probable, 2 verified, 3 strong) and the
consumer picks a minimum tier (default 3).

Coordinates and conventions (documented, not changed):
  pos        x forward, y left, theta = trajectory heading, all in the robot frame at the episode's first row (as released)
  robot      same frame, same rows
  t_s        elapsed seconds from the first row, from the matched bag odometry (`time_measured`); episodes whose bag alignment is
             ambiguous keep the median row spacing and are flagged time_measured=False
  skel       BlazePose WorldLandmarks (33 points, x/y/z, hip-centred, metric-ish), flattened to 99, in the CAMERA frame, not
             rotated into the robot frame and not a metric scene position; skel_vis holds per-joint visibility
Splits: `release` (train/val exactly as released, 16 recordings on both sides) and `controlled` (train/dev/test by recording,
ordered by sha256 of the recording id, label-blind). Normalisation statistics are fitted on the train part of each protocol only.

Output: datasets/scand_stars_aligned/v1_stage2/stage2_v1.npz, episodes.parquet, norm_{release,controlled}.json
Usage: python -m scand_hst.stage2_data
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

WS = Path(__file__).resolve().parents[3]
STARS = WS / "datasets/stars_release/dataset_split"
M = WS / "datasets/scand_stars_aligned/v1_match"
BULK = WS / "datasets/scand_stars_aligned/v1_bulk"
OUT = WS / "datasets/scand_stars_aligned/v1_stage2"
CLASSES = ["avoid", "follow", "overtake", "yield", "not_consider"]
T = 20
TIER = {"strong": 3, "verified": 2, "probable": 1}


def controlled_split(recs, shares=(0.70, 0.15, 0.15)):
    """Recording-level train/dev/test: sha256-ordered recordings fill test, then dev, then train gets the rest."""
    counts = recs.value_counts()
    order = sorted(counts.index, key=lambda r: hashlib.sha256(str(int(r)).encode()).hexdigest())
    total, n_test, n_dev = len(recs), shares[2] * len(recs), shares[1] * len(recs)
    assign, acc = {}, 0
    for r in order:
        if acc < n_test:
            assign[int(r)] = "test"
        elif acc < n_test + n_dev:
            assign[int(r)] = "dev"
        else:
            assign[int(r)] = "train"
        acc += counts[r]
    return recs.map(lambda r: assign[int(r)])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    al = pd.read_parquet(M / "episode_alignment.parquet").sort_values("episode").reset_index(drop=True)
    pm = pd.read_parquet(M / "person_matches.parquet").set_index(["episode", "person"])
    pf = pd.read_parquet(M / "person_frame_alignment.parquet")
    eps = []
    for r in al.itertuples():
        ep = json.loads((STARS / r.split / "ssub" / r.scene / f"episode_{r.episode.rsplit('_', 1)[1]}.json").read_text())
        eps.append((r, ep))
    P = max(len(ep["people_trajectories"]) for _, ep in eps)
    N = len(eps)
    robot = np.full((N, T, 3), np.nan, np.float32)
    t_s = np.full((N, T), np.nan, np.float32)
    pos = np.full((N, P, T, 3), np.nan, np.float32)
    pos_valid = np.zeros((N, P, T), bool)
    person_valid = np.zeros((N, P), bool)
    pid = np.full((N, P), -1, np.int64)
    label = np.full((N, P), -1, np.int8)
    probs = np.full((N, P, 5), np.nan, np.float32)
    skel = np.full((N, P, T, 99), np.nan, np.float32)
    skel_vis = np.full((N, P, T, 33), np.nan, np.float32)
    skel_obs = np.zeros((N, P, T), bool)
    tier = np.zeros((N, P), np.int8)
    time_measured = np.zeros(N, bool)
    index = {e: i for i, (r, _) in enumerate(eps) for e in [r.episode]}
    row_dt = []
    for i, (r, ep) in enumerate(eps):
        robot[i] = np.array(ep["robot_trajectory"], np.float32)[:, 1:]
        t = (np.array(json.loads(r.row_t_ns), np.int64) - int(json.loads(r.row_t_ns)[0])) / 1e9
        t_s[i] = t
        time_measured[i] = r.status == "unique"
        row_dt.append(np.median(np.diff(t)))
    # ambiguous alignments still have a best-fit start; their spacing is not trusted, so use the median of measured episodes
    med = float(np.median([d for d, m in zip(row_dt, time_measured) if m]))
    for i in np.where(~time_measured)[0]:
        t_s[i] = np.arange(T, dtype=np.float32) * med
    for i, (r, ep) in enumerate(eps):
        for p, (name, tr) in enumerate(sorted(ep["people_trajectories"].items(), key=lambda kv: int(kv[0]))):
            a = np.array(tr, np.float32)
            person_valid[i, p] = True
            pid[i, p] = int(name)
            pos[i, p] = a[:, 1:4]
            pos_valid[i, p] = ~((np.abs(a[:, 1]) < 1e-9) & (np.abs(a[:, 2]) < 1e-9))
            label[i, p] = CLASSES.index(ep["people_action_labels"][name])
            pr = ep["people_action_probabilities"][name]
            probs[i, p] = [pr[c] for c in CLASSES]
            m = pm.loc[(r.episode, name)]
            if bool(m.get("strong", False)):
                tier[i, p] = 3
            elif m.status in TIER:
                tier[i, p] = TIER[m.status]
    # skeletons from the matched camera tracks
    pf = pf[pf.present & pf.pose_detected.astype(bool)]
    pose_cache = {}
    for rec, g in pf.groupby("recording"):
        z = np.load(BULK / f"rec{rec}/camera_pose.npz")
        pose_cache[rec] = (z["kp3d"], z["vis"])
    pid_index = {(e, int(p)): j for e, row in zip(range(N), pid) for j, p in enumerate(row) if p >= 0}
    n_skel = 0
    for r in pf.itertuples():
        i = index[r.episode]
        j = pid_index[(i, int(r.person))]
        kp3d, vis = pose_cache[r.recording]
        k = kp3d[int(r.cam_row)]
        if not np.isfinite(k).all():
            continue
        skel[i, j, int(r.row)] = k.reshape(99)
        skel_vis[i, j, int(r.row)] = vis[int(r.cam_row)]
        skel_obs[i, j, int(r.row)] = True
        n_skel += 1

    ep_df = pd.DataFrame({"episode": al.episode, "recording": al.recording.astype(int), "release_split": al.split,
                          "alignment": al.status, "time_measured": time_measured})
    ep_df["controlled_split"] = controlled_split(ep_df.recording)
    ep_df.to_parquet(OUT / "episodes.parquet")
    np.savez_compressed(OUT / "stage2_v1.npz", episode=al.episode.values.astype(str), recording=ep_df.recording.values, robot=robot, t_s=t_s,
                        time_measured=time_measured, pos=pos, pos_valid=pos_valid, person_valid=person_valid, person_id=pid, label=label,
                        probs=probs, skel=skel, skel_vis=skel_vis, skel_obs=skel_obs, skel_tier=tier)

    # normalisation fitted on the train part of each protocol only (finite, valid, non-padding values)
    for name, mask in (("release", ep_df.release_split.eq("train").values), ("controlled", ep_df.controlled_split.eq("train").values)):
        v = pos_valid[mask] & person_valid[mask][..., None]
        xy = pos[mask][..., :2][v]
        k = skel[mask][skel_obs[mask] & (tier[mask][..., None] >= 3)]
        stats = {"fit_on": f"{name} train only", "n_episodes": int(mask.sum()), "pos_xy_mean": xy.mean(0).tolist(), "pos_xy_std": xy.std(0).tolist(),
                 "robot_xy_mean": np.nanmean(robot[mask][..., :2].reshape(-1, 2), 0).tolist(), "robot_xy_std": np.nanstd(robot[mask][..., :2].reshape(-1, 2), 0).tolist(),
                 "skel_mean": np.nanmean(k, 0).tolist() if len(k) else None, "skel_std": np.nanstd(k, 0).tolist() if len(k) else None, "n_skeleton_rows": int(len(k))}
        (OUT / f"norm_{name}.json").write_text(json.dumps(stats, indent=1))

    # summary
    lab = pd.DataFrame({"split": np.repeat(ep_df.controlled_split.values, P), "label": label.ravel(), "valid": person_valid.ravel()})
    lab = lab[lab.valid]
    sup = lab.groupby(["split", "label"]).size().unstack(fill_value=0)
    sup.columns = [CLASSES[c] for c in sup.columns]
    print(f"episodes {N}, max people {P}, person rows {int(person_valid.sum()):,}, skeleton rows {n_skel:,}")
    print("time measured:", int(time_measured.sum()), "of", N, "| median row spacing (s):", round(med, 4))
    print("controlled split episodes:", ep_df.controlled_split.value_counts().to_dict(), "| recordings:", ep_df.groupby("controlled_split").recording.nunique().to_dict())
    print("class support by controlled split (people):\n", sup.to_string())
    print("skeleton tiers (real people):", {t: int(((tier == t) & person_valid).sum()) for t in range(4)})
    print("skeleton rows per tier>=3 person (mean):", round(float(skel_obs[tier >= 3].sum(-1).mean()), 1))


if __name__ == "__main__":
    main()
