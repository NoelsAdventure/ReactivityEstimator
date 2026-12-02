"""Skeleton, head yaw and body yaw for ALL 399 survey people, aligned to the 20-row windows of v1_stage2/stage2a/sns_native_all/sns_test_v1.npz (people.csv gives clip, person, episode, slot).
Same rules as sns_skel_windows.py and cue_windows.py: Stage 1 SNS features (the identity link is SNS's own box), window row r takes raw step round(r*9/19), a cue is never interpolated (missing stays NaN),
yaw = camera yaw - pi/2 + robot heading at that row. Output sns_native_all/cues.npz: skel [E,21,20,99], head, body [E,21,20] (window frame, NaN missing)."""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(_SELF.parents[1]))
from common import WS
B = WS / "datasets/scand_stars_aligned"; D = B / "v1_stage2/stage2a/sns_native_all"; wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
m = pd.read_csv(D / "people.csv"); z = np.load(D / "sns_test_v1.npz"); E = len(z["robot"]); src = np.rint(np.arange(20) * 9 / 19).astype(int)
skel = np.full((E, 21, 20, 99), np.nan, np.float32); head = np.full((E, 21, 20), np.nan, np.float32); body = head.copy(); n_rows = n_sk = n_hd = n_bd = 0; cache = {}
for q in m.itertuples():
    if q.clip not in cache: cache[q.clip] = np.load(B / f"v0_pilot/sns_all/features/{q.clip}.npz", allow_pickle=True)
    f = cache[q.clip]; pi = [str(x) for x in f["person_ids"]].index(str(q.person)); rh = z["robot"][q.episode, :, 2]
    for row in range(20):
        s_ = src[row]; n_rows += 1
        if not f["track_present"][pi, s_]: continue
        if f["pose_detected"][pi, s_]: skel[q.episode, q.slot, row] = f["kp3d"][pi, s_].reshape(99); n_sk += 1
        if f["head_valid"][pi, s_]: head[q.episode, q.slot, row] = wrap(f["head_yaw_camera"][pi, s_] - np.pi / 2 + rh[row]); n_hd += 1
        if f["body_valid"][pi, s_]: body[q.episode, q.slot, row] = wrap(f["body_yaw_camera"][pi, s_] - np.pi / 2 + rh[row]); n_bd += 1
np.savez_compressed(D / "cues.npz", skel=skel, head=head, body=body)
print(f"people {len(m)}, rows {n_rows}: skeleton {n_sk / n_rows:.0%}, head {n_hd / n_rows:.0%}, body {n_bd / n_rows:.0%}; people with any skeleton {int(np.isfinite(skel).any(axis=(2, 3)).sum())}, any head {int(np.isfinite(head).any(axis=2).sum())}")
