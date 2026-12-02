"""BlazePose world-landmark skeletons for the 117 SNS lidar-linked test people, aligned to the 20-row windows of stage2b/sns_lidar/sns_test_v1.npz.
Source: Stage 1 SNS features (v0_pilot/sns_all/features, 10 raw steps per person; the identity link is SNS's own box, so no tier gate). Window row r maps to raw step round(r*9/19);
a skeleton is NEVER interpolated, so a row takes the nearest real step and stays NaN if that step has no pose. Output sns_lidar/skel_windows.npz {skel [E,21,20,99]}."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from common import WS
B = WS / "datasets/scand_stars_aligned"; D = B / "v1_stage2b/stage2b/sns_lidar"
m = pd.read_csv(D / "people_robot.csv"); z = np.load(D / "sns_test_v1.npz"); E = len(z["robot"]); skel = np.full((E, 21, 20, 99), np.nan, np.float32)
src = np.rint(np.arange(20) * 9 / 19).astype(int); n_rows = n_obs = 0
for r in m.itertuples():
    f = np.load(B / f"v0_pilot/sns_all/features/{r.clip}.npz", allow_pickle=True); p = [str(x) for x in f["person_ids"]].index(str(r.person))
    ok = f["pose_detected"][p] & f["track_present"][p]
    for row in range(20):
        n_rows += 1
        if ok[src[row]]: skel[r.episode, r.slot, row] = f["kp3d"][p, src[row]].reshape(99); n_obs += 1
np.savez_compressed(D / "skel_windows.npz", skel=skel)
print(f"people {len(m)}, rows {n_rows}, rows with skeleton {n_obs} ({n_obs / n_rows:.0%}); people with any skeleton {int(np.isfinite(skel).any(axis=(2, 3)).sum())}")
