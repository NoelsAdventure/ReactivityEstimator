"""Visual cues for human -> robot (q_person_action, avoid vs rest) under P2a / P2b. The same 12 cue features as the robot -> human tests (head/body yaw from the SNS images, rotated camera -> window frame, relative to
heading, to each other and to the bearing to the robot, plus valid-row shares) are added at the probe to the frozen latents. Inputs: SCAND-matched LiDAR trajectories (2B encoders, 3 seeds each, 117 people) and the SNS-native
trajectories (2A seed-0 encoders, 136 people). Arms: latent only | latent + cues | latent + cues without the valid-share columns | latent + cues shuffled across people (null) | cues only. Cue columns are standardised with the
human set's own mean/std (no labels). Usage: python stage2/survey/hum_p2r_cues.py -> humanlabel/p2r_cues.json"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(_SELF.parents[1]))
import hum_p2r_p2ab as H   # sets the S2_* environment and provides protocol / summarize
from hum_p2r_p2ab import D2A, D2B, SEEDS, WS, protocol, summarize
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi; B = WS / "datasets/scand_stars_aligned"


def build(people, npz):
    z = np.load(npz); n = len(people); src = np.rint(np.arange(20) * 9 / 19).astype(int); hh = np.full((n, 20), np.nan); bb = np.full((n, 20), np.nan)
    for i, r in enumerate(people.itertuples()):
        f = np.load(B / f"v0_pilot/sns_all/features/{r.clip}.npz", allow_pickle=True); p = [str(x) for x in f["person_ids"]].index(str(r.person)); rh = z["robot"][r.episode, :, 2]
        for row in range(20):
            s = src[row]
            if f["track_present"][p, s] and f["head_valid"][p, s]: hh[i, row] = wrap(f["head_yaw_camera"][p, s] - np.pi / 2 + rh[row])
            if f["track_present"][p, s] and f["body_valid"][p, s]: bb[i, row] = wrap(f["body_yaw_camera"][p, s] - np.pi / 2 + rh[row])
    pos = np.stack([z["pos"][e, s] for e, s in zip(people.episode.values, people.slot.values)]); hd = pos[..., 2]; rob = np.stack([z["robot"][e] for e in people.episode.values]); bear = np.arctan2(rob[..., 1] - pos[..., 1], rob[..., 0] - pos[..., 0])
    F = np.zeros((n, 12), np.float32); hok, bok = np.isfinite(hh), np.isfinite(bb)
    def circ(d, ok, k):
        m = ok.sum(-1); F[:, k] = np.where(ok, np.cos(np.nan_to_num(d)), 0).sum(-1) / np.maximum(m, 1); F[:, k + 1] = np.where(ok, np.sin(np.nan_to_num(d)), 0).sum(-1) / np.maximum(m, 1)
    circ(wrap(bb - hd), bok, 0); circ(wrap(hh - hd), hok, 2); circ(wrap(hh - bb), hok & bok, 4); circ(wrap(hh - bear), hok, 6); circ(wrap(bb - bear), bok, 8); F[:, 10], F[:, 11] = bok.mean(-1), hok.mean(-1)
    return (F - F.mean(0)) / (F.std(0) + 1e-6), float(F[:, 11].mean() * 0 + hok.any(-1).mean()), float(bok.any(-1).mean())


def arms(Z, F, y, recs, clips, perm):
    out = {}
    for nm, X in (("latent only", Z), ("latent + cues", np.concatenate([Z, F], 1)), ("latent + cues, no valid-share columns", np.concatenate([Z, F[:, :10]], 1)), ("latent + cues shuffled across people (null)", np.concatenate([Z, F[perm]], 1)), ("cues only", F)):
        out[nm] = summarize(protocol(X, y, recs, variants=("plain",)), y, clips)
    return out


def main():
    nat = pd.read_csv(D2A / "sns_test/people.csv"); pl = pd.read_csv(WS / "datasets/scand_stars_aligned/v1_stage2/stage3_p2r/p2r_test.csv"); nat = nat.merge(pl[["clip", "person", "label"]].rename(columns={"label": "plabel"}), on=["clip", "person"], how="left", validate="1:1")
    yn = (nat.plabel.values == 0).astype(int); lid = pd.read_csv(D2B / "sns_lidar/people.csv"); yl = (lid.label.values == 0).astype(int)
    Fn, hn, bn = build(nat, D2A / "sns_test/sns_test_v1.npz"); Fl, hl, bl = build(lid, D2B / "sns_lidar/sns_test_v1.npz"); out = {"cue_coverage": {"native_people_with_head_cue": hn, "native_people_with_body_cue": bn, "lidar_people_with_head_cue": hl, "lidar_people_with_body_cue": bl}, "lidar": {}, "native": {}}
    pn, pl_ = np.random.default_rng(0).permutation(len(yn)), np.random.default_rng(0).permutation(len(yl))
    for fw in ("stars", "hybrid"):
        for s in SEEDS:
            run = f"{fw}_lidar_m_s{s}"; lat = np.load(D2B / run / "latents.npz"); Z = (np.load(D2B / run / "human_latents.npy") - lat["train"].mean(0)) / (lat["train"].std(0) + 1e-6)
            out["lidar"][run] = arms(Z, Fl, yl, lid.recording.values, lid["clip"].values, pl_); print(run, "done", flush=True)
    for nm, run, f in (("STARS 2A seed 0", "stars_release_m_s0", "latents_stars.npy"), ("hybrid 2A seed 0, physical time", "hybrid_release_m_s0", "latents_hybrid.npy")):
        lat = np.load(D2A / run / "latents.npz"); Z = (np.load(D2A / "sns_test" / f) - lat["train"].mean(0)) / (lat["train"].std(0) + 1e-6); out["native"][nm] = arms(Z, Fn, yn, nat.recording.values, nat["clip"].values, pn); print(nm, "done", flush=True)
    (D2B / "humanlabel/p2r_cues.json").write_text(json.dumps(out, indent=1)); print("wrote")


if __name__ == "__main__":
    main()
