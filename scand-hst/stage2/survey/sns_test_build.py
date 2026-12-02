"""Stage 2A human-labelled test: build SNS windows from the raw clips and embed them with the frozen STARS encoder (no retraining).

Source: datasets/socialnav_sub/data (60 clips, 10 steps each). Frame: robot frame of step 0, as the STARS windows (checked: clip graphs built this way
reproduce STARS's own social_nav_eval_combined.h5 edges for 35 of 60 clips, see sns_verify_eval.py). Labels: human vote distribution of
`q_robot_action_pN` (robot's action toward person N; the eval h5 stores exactly this question, not q_person_action). Hard label = argmax over the
fixed class order (avoid, follow, overtake, yield, not_consider), ties go to the lower index and are flagged.
Windows: 10 raw steps linearly interpolated to the 20 steps the encoders were trained on (STARS does the same, 10 -> 40). Elapsed time is physical:
raw spacing 0.2569 s (median of the matched STARS windows; assumption), so the 20 rows span 2.3 s, not the 4.9 s of training windows.
People: annotated people with all 10 steps observed (no filling). Others are counted and left out of both models' inputs.
Output: v1_stage2/stage2a/sns_test/sns_test_v1.npz, people.csv, and stars latents.
"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(_SELF.parents[1]))
from common import OUT, T, load_store
from sns_verify_eval import SNS, clip_arrays

CLS = {"avoiding": 0, "following": 1, "overtaking": 2, "yielding to": 3, "not considering": 4}
RAW_DT = 0.2569
dst = OUT / "sns_test"; dst.mkdir(parents=True, exist_ok=True)

def interp_xy(a, n=T):
    x = np.linspace(0, a.shape[0] - 1, n); i = np.arange(a.shape[0])
    return np.stack([np.interp(x, i, a[:, k]) for k in range(a.shape[1])], 1)

def interp_pose(a, n=T):  # [10,3] x,y,theta; heading through cos/sin so the wrap at +-pi is safe
    xy = interp_xy(a[:, :2], n); c, s = interp_xy(np.cos(a[:, 2:3]), n)[:, 0], interp_xy(np.sin(a[:, 2:3]), n)[:, 0]
    return np.concatenate([xy, np.arctan2(s, c)[:, None]], 1).astype(np.float32)

clips = sorted(p.name for p in (SNS / "human_labels").iterdir() if (p / "common_answers.json").exists())
rows, robots, peoples, probs_all, skipped = [], [], [], [], []
for c in clips:
    robot, people = clip_arrays(c); ca = json.loads((SNS / f"human_labels/{c}/common_answers.json").read_text())
    ids = [i for i in sorted(people) if np.isfinite(people[i]).all() and f"q_robot_action_p{i}" in ca]
    skipped += [(c, i, int(np.isfinite(people[i]).all(1).sum())) for i in sorted(people) if i not in ids]
    if not ids: continue
    pr = np.zeros((len(ids), 5), np.float32)
    for k, i in enumerate(ids):
        for s, p in zip(ca[f"q_robot_action_p{i}"], ca[f"q_robot_action_p{i}_probabilities"]): pr[k, CLS[s]] = p
    robots.append(interp_pose(robot)); peoples.append([interp_pose(people[i]) for i in ids]); probs_all.append(pr)
    for k, i in enumerate(ids):
        mx = pr[k].max(); rows.append({"clip": c, "recording": int(c.split("_")[0]), "person": i, "label": int(pr[k].argmax()), "tie": int((pr[k] == mx).sum() > 1),
                                       "n_answers": int(ca[f"q_robot_action_p{i}_n_answers"]), "episode": len(robots) - 1, "slot": k})
meta = pd.DataFrame(rows); meta.to_csv(dst / "people.csv", index=False)
E_, P = len(robots), 21  # padded to the training store's slot count (the batch builder buckets agents up to 21)
pos = np.full((E_, P, T, 3), np.nan, np.float32); pv = np.zeros((E_, P), bool); probs = np.full((E_, P, 5), np.nan, np.float32)
for e, (pp, pr) in enumerate(zip(peoples, probs_all)):
    for k in range(len(pp)): pos[e, k] = pp[k]; pv[e, k] = True; probs[e, k] = pr[k]
t_s = np.tile(np.linspace(0, 9 * RAW_DT, T, dtype=np.float32), (E_, 1))
np.savez_compressed(dst / "sns_test_v1.npz", robot=np.stack(robots), pos=pos, person_valid=pv, pos_valid=np.repeat(pv[:, :, None], T, 2), t_s=t_s, probs=probs,
                    label=np.where(pv, probs.argmax(-1), -1).astype(np.int8), episode=meta["clip"].unique().astype(str))
names = ["avoid", "follow", "overtake", "yield", "not_consider"]
print("windows", E_, "| labelled people with complete 10-step tracks:", len(meta), "| left out (fewer than 10 observed steps):", len(skipped), "| recordings", meta.recording.nunique())
print("class counts:", {n: int((meta.label == i).sum()) for i, n in enumerate(names)}, "| ties:", int(meta.tie.sum()), "| votes per person (min/median):", meta.n_answers.min(), int(meta.n_answers.median()))
