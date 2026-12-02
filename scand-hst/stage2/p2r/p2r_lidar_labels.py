"""Rule-v2 labels from LIDAR trajectories for the matched people of the full STARS store (encoder inputs stay the released STARS trajectories).
Matched = person_matches status verified or probable with an assigned lidar track. The rule only reads rows 0..9, so a person qualifies when the lidar track covers those 10 row
times (tolerance 0.25 s, no extrapolation). Robot rows 0..9 are the released robot rows. Output: stage3_p2r/lidar_rule_full.npz (label [N,21], matched [N,21]) + comparison with the
rule on the released trajectories of the same people."""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(_SELF.parents[1])); sys.path.insert(0, str(_SELF.parents[2] / "src"))
from scand_hst import match_core as mc
from common import WS, load_store
from p2r_data import P2R, rule_v2

M = WS / "datasets/scand_stars_aligned/v1_match"; st = load_store(); row_of = {e: i for i, e in enumerate(st["episode"])}
al = pd.read_parquet(M / "episode_alignment.parquet").set_index("episode"); pm = pd.read_parquet(M / "person_matches.parquet")
pm = pm[pm.status.isin(["verified", "probable"]) & pm.lidar_assigned.notna()]
N, P = st["person_valid"].shape; lab = np.zeros((N, P), bool); matched = np.zeros((N, P), bool); gap = 0
for e, g in pm.groupby("episode"):
    if e not in al.index: continue
    a = al.loc[e]; rec = int(a.recording); tq = np.array(json.loads(a.row_t_ns), np.int64)[:10]; i = row_of[e]
    _, ox, oy, oa = mc.odom(rec); k0 = int(a.start_odom_idx); c, s = np.cos(oa[k0]), np.sin(oa[k0]); trk = mc.tracks(rec, "lidar")
    for r in g.itertuples():
        t, xy = trk[int(r.lidar_assigned)]; j = np.searchsorted(t, tq); near = np.minimum(np.abs(t[np.clip(j, 0, len(t) - 1)] - tq), np.abs(t[np.clip(j - 1, 0, len(t) - 1)] - tq))
        if (near > 0.25e9).any() or tq.min() < t[0] - 0.25e9 or tq.max() > t[-1] + 0.25e9: gap += 1; continue
        slot = np.where(st["person_id"][i] == int(r.person))[0]
        if not len(slot): continue
        d = np.stack([np.interp(tq, t, xy[:, 0]), np.interp(tq, t, xy[:, 1])], 1) - [ox[k0], oy[k0]]
        loc = np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], 1)
        lab[i, slot[0]] = bool(rule_v2(st["robot"][i, :10, :2], loc)); matched[i, slot[0]] = True
rel = rule_v2(st["robot"][:, None, :10, :2], st["pos"][:, :, :10, :2]) & st["person_valid"]
np.savez_compressed(P2R / "lidar_rule_full.npz", label=lab, matched=matched, released_rule=rel)
m = matched; a, b = lab[m], rel[m]
print("linked people", len(pm), "| lidar covers rows 0..9:", int(m.sum()), "| dropped for gaps", gap)
print("rule-avoid on lidar: %d (%.1f%%) | on released trajectories, same people: %d (%.1f%%) | agree %.3f | both avoid %d"%(a.sum(), 100*a.mean(), b.sum(), 100*b.mean(), (a == b).mean(), (a & b).sum()))
