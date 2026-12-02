"""Same diagnostic as cue_probe.py but scored on the 117 SNS human-labelled lidar people (P3: train on STARS labels, test on human q_robot_action). Human cues come from the Stage 1 SNS
BlazePose features (nearest real step per window row, never interpolated), rotated to the window frame with the same rule as cue_features.py. Cue features are standardised with train statistics."""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(_SELF.parents[1]))
from common import OUT, WS, fit_probe, load_store, metrics, probe_predict, split_indices, target_nodes
B = WS / "datasets/scand_stars_aligned"; D = OUT / "sns_lidar"; store = load_store(); sp = split_indices(store); c = np.load(B / "v1_stage2b/cues_lidar.npz")
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
def feats(head, body, hok, bok, pos, rob):
    hd = pos[..., 2]; xy = pos[..., :2]; bearing = np.arctan2((rob[..., :2] - xy)[..., 1], (rob[..., :2] - xy)[..., 0]); F = np.zeros(head.shape[:2] + (10,), np.float32)
    def circ(delta, ok, k):
        n = ok.sum(-1); F[..., k] = np.where(ok, np.cos(delta), 0).sum(-1) / np.maximum(n, 1); F[..., k + 1] = np.where(ok, np.sin(delta), 0).sum(-1) / np.maximum(n, 1)
    circ(wrap(body - hd), bok, 0); circ(wrap(head - hd), hok, 2); circ(wrap(head - body), hok & bok, 4); circ(wrap(head - bearing), hok, 6); circ(wrap(body - bearing), bok, 8); return F
Ftr = feats(c["head"], c["body"], c["head_ok"], c["body_ok"], store["pos"], store["robot"][:, None])
r, p, ytr = target_nodes(store, sp["train"]); r2, p2, ydev = target_nodes(store, sp["dev"]); ftr, fdv = Ftr[r, p], Ftr[r2, p2]
# human cues
m = pd.read_csv(D / "people_robot.csv"); z = np.load(D / "sns_test_v1.npz"); E = len(z["robot"]); src = np.rint(np.arange(20) * 9 / 19).astype(int)
hh, bb = np.full((E, 21, 20), np.nan, np.float32), np.full((E, 21, 20), np.nan, np.float32)
for q in m.itertuples():
    f = np.load(B / f"v0_pilot/sns_all/features/{q.clip}.npz", allow_pickle=True); pi = [str(x) for x in f["person_ids"]].index(str(q.person)); rh = z["robot"][q.episode, :, 2]
    for row in range(20):
        s = src[row]
        if f["track_present"][pi, s] and f["head_valid"][pi, s]: hh[q.episode, q.slot, row] = wrap(f["head_yaw_camera"][pi, s] - np.pi / 2 + rh[row])
        if f["track_present"][pi, s] and f["body_valid"][pi, s]: bb[q.episode, q.slot, row] = wrap(f["body_yaw_camera"][pi, s] - np.pi / 2 + rh[row])
Fh = feats(np.nan_to_num(hh), np.nan_to_num(bb), np.isfinite(hh), np.isfinite(bb), z["pos"], z["robot"][:, None])[m.episode.values, m.slot.values]; yh = m.label.values
print("human people", len(m), "with head cue", int((np.isfinite(hh).any(-1)).sum()), "body cue", int((np.isfinite(bb).any(-1)).sum()))
mu, sd = ftr.mean(0), ftr.std(0) + 1e-6; ftr, fdv, Fh = [(a - mu) / sd for a in (ftr, fdv, Fh)]
res = {}; rng = np.random.default_rng(0)
for fw in ("stars", "hybrid"):
    for seed in range(3):
        run = f"{fw}_lidar_m_s{seed}"; lat = np.load(OUT / run / "latents.npz"); hl = np.load(OUT / run / "human_latents.npy"); out = {}
        for name in ("latent", "+cues", "+shuffled_cues"):
            if name == "latent": X = {"tr": lat["train"], "dv": lat["dev"], "te": hl}
            else:
                a, b2, h = ftr, fdv, Fh
                if name == "+shuffled_cues": a, b2, h = a[rng.permutation(len(a))], b2[rng.permutation(len(b2))], h[rng.permutation(len(h))]
                X = {"tr": np.concatenate([lat["train"], a], 1), "dv": np.concatenate([lat["dev"], b2], 1), "te": np.concatenate([hl, h], 1)}
            mu2, sd2 = X["tr"].mean(0), X["tr"].std(0) + 1e-6; X = {k: (v - mu2) / sd2 for k, v in X.items()}
            preds = [probe_predict(fit_probe(X["tr"], ytr, X["dv"], ydev, seed=h)[0], X["te"]) for h in range(3)]
            out[name] = float(np.mean([metrics(yh, p)["macro_F1_3"] for p in preds]))
        res[run] = out; print(run, {k: round(v, 3) for k, v in out.items()})
summary = {fw: {k: float(np.mean([res[f"{fw}_lidar_m_s{s}"][k] for s in range(3)])) for k in ("latent", "+cues", "+shuffled_cues")} for fw in ("stars", "hybrid")}
json.dump({"per_run": res, "mean": summary}, open(WS / "scand-hst/reports/cue_probe_p3.json", "w"), indent=1); print(json.dumps(summary, indent=1))
