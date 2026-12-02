"""How many survey people gain a camera-LiDAR link when the mean bearing-residual limit of the unify link rule is loosened (1.5 -> 2.0 / 3.0 degrees)?
For each survey person whose camera track was confirmed by the survey box (stage2b/sns_box_link.csv, column `truth`), take the unify link candidates of that camera track (loose linking, no residual limit) and record the best link's support
(n_match, match_frac) and mean absolute bearing residual. Output: datasets/scand_stars_aligned/v1_stage2f/unify_survey_links.csv and a printed count per limit. Usage: python -m scand_hst.unify_survey_links"""
import sys
import numpy as np, pandas as pd
from . import unify_assoc as A
from .unify_review_set import candidates  # noqa: F401  (same loaders)
WS = A.REP.parents[1]; B = WS / "datasets/scand_stars_aligned"
nat = pd.read_csv(B / "v1_stage2/stage2a/sns_native_all/people.csv"); lk = pd.read_csv(B / "v1_stage2b/stage2b/sns_box_link.csv")[["clip", "person", "truth"]]
nat["person"] = nat.person.astype(int); lk["person"] = lk.person.astype(int); m = nat.merge(lk, on=["clip", "person"], how="inner"); rows = []
cal = A.calibration_refit()
for rec, g in m.groupby("recording"):
    cam0, ks, old = A.load(rec); cam = cam0[(cam0.y1 - cam0.y0) >= 80]; pairs = A.frame_candidates(rec, cam, ks, cal); loose = A.link_tracks(pairs, cam, max_dtheta=99.0)
    for q in g.itertuples():
        c = int(q.truth); sub = loose[loose.cam_track == c]
        if len(sub) == 0: rows.append({"clip": q.clip, "person": q.person, "recording": rec, "cam_track": c, "n_match": 0, "match_frac": 0.0, "mean_abs_dtheta_deg": np.nan, "status": "none", "lidar_track": -1}); continue
        r = sub.sort_values("match_frac", ascending=False).iloc[0]
        rows.append({"clip": q.clip, "person": q.person, "recording": rec, "cam_track": c, "n_match": int(r.n_match), "match_frac": float(r.match_frac), "mean_abs_dtheta_deg": float(r.mean_abs_dtheta_deg), "status": r.status, "lidar_track": int(r.lidar_track)})
    print(rec, len(g), flush=True)
df = pd.DataFrame(rows); df.to_csv(B / "v1_stage2f/unify_survey_links.csv", index=False)
fused = pd.read_csv(B / "v1_stage2f/stage2f/sns_native_all/people.csv"); fk = set(zip(fused["clip"], fused.person.astype(int)))
ok = df.status.isin(["linked", "ambiguous"]) & (df.n_match >= A.MIN_MATCH) & (df.match_frac >= A.MIN_FRAC)
print("box-confirmed survey people", len(df), "| with support (n_match, match_frac) :", int(ok.sum()))
for lim in (1.5, 2.0, 3.0): print(f"  mean residual <= {lim} deg:", int((ok & (df.mean_abs_dtheta_deg <= lim)).sum()), "| of those not already in the 202 fused set:", int(sum((c, p) not in fk for c, p in zip(df[ok & (df.mean_abs_dtheta_deg <= lim)]["clip"], df[ok & (df.mean_abs_dtheta_deg <= lim)].person))))
