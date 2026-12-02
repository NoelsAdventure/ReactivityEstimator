"""Confound controls for the 'cue features alone' result in hum_person_cues.py (human -> robot, AUROC on 117 people / 14 avoid): (a) cue PRESENCE only (is a head / body cue available at all, i.e. was the person seen by the camera);
(b) trajectory geometry only (walking direction relative to the bearing to the robot, no visual cue); (c) the 10 cue features restricted to the people that have a cue (subset AUROC, against the hybrid latent probe on the same subset)."""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(_SELF.parents[1]))
from common import OUT
import hum_eval as H, hum_arms as A
import hum_person_cues as C

store, sp, Y, R = C.store, C.sp, C.Y, C.R; ytr, ydv, yh = C.ytr, C.ydv, C.yh; wrap = C.wrap


def geom(pos, valid, rob):
    hd = pos[..., 2]; xy = pos[..., :2]; bearing = np.arctan2((rob[..., :2] - xy)[..., 1], (rob[..., :2] - xy)[..., 0]); d = wrap(hd - bearing); n = np.maximum(valid.sum(-1), 1)
    dist = np.linalg.norm(rob[..., :2] - xy, axis=-1)
    return np.stack([np.where(valid, np.cos(d), 0).sum(-1) / n, np.where(valid, np.sin(d), 0).sum(-1) / n, np.where(valid, dist, 0).sum(-1) / n], -1).astype(np.float32)


def main():
    c = np.load(C.B / "v1_stage2b/cues_lidar.npz"); pres_all = np.stack([c["head_ok"].any(-1), c["body_ok"].any(-1)], -1).astype(np.float32)
    pres = {k: pres_all[R[k][0], R[k][1]] for k in ("train", "dev")}; G = geom(store["pos"], store["pos_valid"], store["robot"][:, None]); g = {k: G[R[k][0], R[k][1]] for k in ("train", "dev")}
    m = pd.read_csv(H.D / "people_robot.csv"); z = np.load(H.D / "sns_test_v1.npz"); ep, sl = m.episode.values, m.slot.values
    Gh = geom(z["pos"], z["pos_valid"], z["robot"][:, None])[ep, sl]
    Fc = C.cues(); has_h = (np.abs(Fc["human"]).sum(1) > 0)  # people whose cue features are not all (standardised) zeros is not reliable; use the raw presence below
    # human presence from the SNS features (same construction as hum_person_cues.cues)
    B = C.B; src = np.rint(np.arange(20) * 9 / 19).astype(int); hp = np.zeros((len(m), 2), np.float32)
    for i, q in enumerate(m.itertuples()):
        f = np.load(B / f"v0_pilot/sns_all/features/{q.clip}.npz", allow_pickle=True); pi = [str(x) for x in f["person_ids"]].index(str(q.person))
        hp[i, 0] = float(f["head_valid"][pi][src].any() and f["track_present"][pi][src].any()); hp[i, 1] = float(f["body_valid"][pi][src].any() and f["track_present"][pi][src].any())
    out = {}
    def probe(name, tr, dv, hu):
        mu, sd = tr.mean(0), tr.std(0) + 1e-6; tr, dv, hu = [(a - mu) / sd for a in (tr, dv, hu)]
        p = np.mean([A.probs(A.train_head("person", tr, A.onehot(ytr, 2), dv, ydv, seed=h)[0], hu) for h in range(3)], 0); s = H.score("person", yh, p)
        out[name] = {"AUROC": s["AUROC"], "ci": H.boot_ci("person", yh, p, "AUROC"), "probs": p}; print(f"{name:46s} AUROC {s['AUROC']:.3f} {[round(x, 2) for x in out[name]['ci']]}", flush=True)
    probe("cue presence only (head, body available)", pres["train"], pres["dev"], hp)
    probe("trajectory geometry only (no visual cue)", g["train"], g["dev"], Gh)
    probe("geometry + presence", np.concatenate([g["train"], pres["train"]], 1), np.concatenate([g["dev"], pres["dev"]], 1), np.concatenate([Gh, hp], 1))
    out["_note"] = "all 117 human-test people have at least one head or body cue on at least one step (they were selected for a camera link), so a with/without-cue subset comparison is empty"
    for k, v in out.items():
        if isinstance(v, dict) and "probs" in v: v.pop("probs")
    (OUT / "humanlabel" / "person_cue_controls.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
