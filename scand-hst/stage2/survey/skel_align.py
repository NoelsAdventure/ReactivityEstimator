"""Align the released-store skeletons (BlazePose world landmarks, camera frame) to the 2B lidar store, WITHOUT modifying either store.
Each lidar person is mapped to the same (episode, person_id) in v1_stage2; a skeleton row is kept only when observed AND the person's link tier >= 3 (the convention of
smoke_backbone.py / stage2_data.py). Everything else stays NaN (masked by PreprocessLayer). Output: v1_stage2b/skel_aligned.npz {skel [N,21,20,99]}."""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(_SELF.parents[1]))
from common import WS
D = WS / "datasets/scand_stars_aligned"
a = dict(np.load(D / "v1_stage2/stage2_v1.npz")); SD = os.environ.get("ALIGN_DIR", "v1_stage2b"); b = dict(np.load(D / SD / "stage2_v1.npz"));  # ALIGN_DIR: which derived store to align the released skeletons to (default the 2B LiDAR store)
  # dict(): np.load is lazy and would re-read the archive on every access
ea = {e: i for i, e in enumerate(a["episode"])}
out = np.full(b["pos"].shape[:3] + (99,), np.nan, np.float32); n_p = n_r = n_obs = 0
for i, e in enumerate(b["episode"]):
    i2 = ea[e]
    for j in np.where(b["person_valid"][i])[0]:
        j2 = np.where(a["person_id"][i2] == b["person_id"][i, j])[0]; assert len(j2) == 1; j2 = j2[0]; n_p += 1
        if a["skel_tier"][i2, j2] < 3: continue
        ok = a["skel_obs"][i2, j2]; n_obs += int(ok.sum()); n_r += 1; out[i, j, ok] = a["skel"][i2, j2][ok]
np.savez_compressed(D / SD / "skel_aligned.npz", skel=out)
print(f"lidar people {n_p}; with tier>=3 skeleton {n_r}; skeleton rows {n_obs} of {n_p * 20} ({n_obs / (n_p * 20):.0%})")
