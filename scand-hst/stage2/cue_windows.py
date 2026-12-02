"""Head / body yaw (window frame) for SNS human-test windows from the Stage 1 SNS BlazePose features: nearest real step per window row (never interpolated), psi - pi/2 + robot heading (same rule as cue_features.py).
Used for the head-orientation input of the hybrid and for the cue-feature probes. window dir D holds people_robot.csv and sns_test_v1.npz."""
import numpy as np, pandas as pd
from common import WS

B = WS / "datasets/scand_stars_aligned"; wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


def human_head_body(D):
    m = pd.read_csv(D / "people_robot.csv"); z = np.load(D / "sns_test_v1.npz"); E = len(z["robot"]); src = np.rint(np.arange(20) * 9 / 19).astype(int)
    hh, bb = np.full((E, 21, 20), np.nan, np.float32), np.full((E, 21, 20), np.nan, np.float32)
    for q in m.itertuples():
        f = np.load(B / f"v0_pilot/sns_all/features/{q.clip}.npz", allow_pickle=True); pi = [str(x) for x in f["person_ids"]].index(str(q.person)); rh = z["robot"][q.episode, :, 2]
        for row in range(20):
            s_ = src[row]
            if f["track_present"][pi, s_] and f["head_valid"][pi, s_]: hh[q.episode, q.slot, row] = wrap(f["head_yaw_camera"][pi, s_] - np.pi / 2 + rh[row])
            if f["track_present"][pi, s_] and f["body_valid"][pi, s_]: bb[q.episode, q.slot, row] = wrap(f["body_yaw_camera"][pi, s_] - np.pi / 2 + rh[row])
    return hh, bb
