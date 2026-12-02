"""Visual cues from the SNS images themselves (Stage 1 BlazePose + YuNet features per SNS clip, no SCAND matching) added to the 2A latents of the SNS-native people, under the human-label protocols P2a (grouped CV) and P2b (fixed split).
Cue features (12): circular mean cos/sin of body-yaw minus heading, head-yaw minus heading, head minus body, head minus bearing to the robot, body minus bearing to the robot, plus the share of rows with a valid body / head cue. Yaw is rotated
camera -> window frame (psi - pi/2 + robot heading); heading is the SNS person's own yaw. Arms: latent only | latent + cues | cues only | latent + cues shuffled across people (null). Features are standardised on the training part of each fold.
Usage: python stage2/survey/sns_native_cues.py -> sns_test/native_cues.json"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(_SELF.parents[1]))
from common import WS, fit_probe, metrics, probe_predict
from sns_native_eval import D2A, SEEDS, boot, f3, fit, fixed_split, folds, pred

wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi; B = WS / "datasets/scand_stars_aligned"


def build():
    nat = pd.read_csv(D2A / "sns_test/people.csv"); z = np.load(D2A / "sns_test/sns_test_v1.npz"); src = np.rint(np.arange(20) * 9 / 19).astype(int); hh = np.full((len(nat), 20), np.nan); bb = np.full((len(nat), 20), np.nan); n_pose = 0
    for i, r in enumerate(nat.itertuples()):
        f = np.load(B / f"v0_pilot/sns_all/features/{r.clip}.npz", allow_pickle=True); p = [str(x) for x in f["person_ids"]].index(str(r.person)); rh = z["robot"][r.episode, :, 2]
        for row in range(20):
            s = src[row]
            if f["track_present"][p, s] and f["head_valid"][p, s]: hh[i, row] = wrap(f["head_yaw_camera"][p, s] - np.pi / 2 + rh[row])
            if f["track_present"][p, s] and f["body_valid"][p, s]: bb[i, row] = wrap(f["body_yaw_camera"][p, s] - np.pi / 2 + rh[row])
    pos = np.stack([z["pos"][e, s] for e, s in zip(nat.episode.values, nat.slot.values)]); hd = pos[..., 2]; rob = np.stack([z["robot"][e] for e in nat.episode.values]); bear = np.arctan2(rob[..., 1] - pos[..., 1], rob[..., 0] - pos[..., 0])
    F = np.zeros((len(nat), 12), np.float32); hok, bok = np.isfinite(hh), np.isfinite(bb)
    def circ(delta, ok, k):
        n = ok.sum(-1); F[:, k] = np.where(ok, np.cos(np.nan_to_num(delta)), 0).sum(-1) / np.maximum(n, 1); F[:, k + 1] = np.where(ok, np.sin(np.nan_to_num(delta)), 0).sum(-1) / np.maximum(n, 1)
    circ(wrap(bb - hd), bok, 0); circ(wrap(hh - hd), hok, 2); circ(wrap(hh - bb), hok & bok, 4); circ(wrap(hh - bear), hok, 6); circ(wrap(bb - bear), bok, 8); F[:, 10], F[:, 11] = bok.mean(-1), hok.mean(-1); return nat, F


def cv(X, y, recs, clips, seed_shuffle=None):
    pooled = {s: np.full(len(y), -1) for s in SEEDS}
    for tr, dv, te in folds(recs):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; Z = (X - mu) / sd
        for s in SEEDS: pooled[s][te] = pred(fit(Z[tr], y[tr], Z[dv], y[dv], seed=s)[0], Z[te])
    P = [pooled[s] for s in SEEDS]; tr, dv, te = fixed_split(recs); mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; Z = (X - mu) / sd; P2 = [pred(fit(Z[tr], y[tr], Z[dv], y[dv], seed=s)[0], Z[te]) for s in SEEDS]
    a = float(np.mean([f3(y, p) for p in P])); ci = boot(clips, lambda ix: float(np.mean([f3(y[ix], p[ix]) for p in P]))); return {"P2a": a, "P2a_ci": ci, "P2b": float(np.mean([f3(y[te], p) for p in P2])), "P2b_n": int(len(te))}


def main():
    nat, F = build(); y = nat.label.values.astype(int); recs, clips = nat.recording.values, nat["clip"].values; rng = np.random.default_rng(0); perm = rng.permutation(len(y)); out = {"people": int(len(y)), "head_cue_rows_share": float(F[:, 11].mean()), "body_cue_rows_share": float(F[:, 10].mean()), "rows": {}}
    for nm, f in (("STARS 2A seed 0", "latents_stars.npy"), ("hybrid 2A seed 0 (physical time)", "latents_hybrid.npy")):
        H = np.load(D2A / "sns_test" / f)
        out["rows"][nm] = {"latent only": cv(H, y, recs, clips), "latent + cues": cv(np.concatenate([H, F], 1), y, recs, clips), "latent + cues, no valid-share columns": cv(np.concatenate([H, F[:, :10]], 1), y, recs, clips),
                           "latent + cues shuffled across people (null)": cv(np.concatenate([H, F[perm]], 1), y, recs, clips), "cues only": cv(F, y, recs, clips), "cues only, no valid-share columns": cv(F[:, :10], y, recs, clips)}
        print(nm, {k: round(v["P2a"], 3) for k, v in out["rows"][nm].items()}, flush=True)
    (D2A / "sns_test/native_cues.json").write_text(json.dumps(out, indent=1)); print("always not_consider F1_3:", round(f3(y, np.full(len(y), 4)), 3), "| head cue rows %.0f%%, body %.0f%%" % (100 * out["head_cue_rows_share"], 100 * out["body_cue_rows_share"]))


if __name__ == "__main__":
    main()
