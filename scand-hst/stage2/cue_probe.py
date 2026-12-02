"""Diagnostic: do head/body yaw cues add anything to frozen motion-only latents? Same linear probe as the ablation (100% labels, 3 head seeds), P1 on the lidar store (427 test people).
Variants per baseline encoder: latent only | latent + cues (window frame, 'transposed') | latent + raw camera-frame cues | latent + cues shuffled across people (null) | cues only.
Features (12): circ. mean cos/sin of body-heading, head-heading, head-body, head-to-robot-bearing, body-to-robot-bearing, plus valid-row fractions for body and head; missing -> 0.
Usage: S2_STORE=.. S2_OUT=.. python stage2/cue_probe.py"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from common import OUT, WS, fit_probe, load_store, metrics, probe_predict, split_indices, target_nodes
B = WS / "datasets/scand_stars_aligned"; store = load_store(); sp = split_indices(store); c = np.load(B / "v1_stage2b/cues_lidar.npz")
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
pos, hd = store["pos"][..., :2], store["pos"][..., 2]; rob = store["robot"][:, None, :, :2]; bearing = np.arctan2((rob - pos)[..., 1], (rob - pos)[..., 0])  # person -> robot, window frame
def feats(head, body, hok, bok):
    F = np.zeros(head.shape[:2] + (12,), np.float32)
    def circ(delta, ok, k):
        n = ok.sum(-1); cs = np.where(ok, np.cos(delta), 0).sum(-1) / np.maximum(n, 1); sn = np.where(ok, np.sin(delta), 0).sum(-1) / np.maximum(n, 1); F[..., k], F[..., k + 1] = cs, sn
    circ(wrap(body - hd), bok, 0); circ(wrap(head - hd), hok, 2); circ(wrap(head - body), hok & bok, 4); circ(wrap(head - bearing), hok, 6); circ(wrap(body - bearing), bok, 8)
    F[..., 10], F[..., 11] = bok.mean(-1), hok.mean(-1); return F
Fw = feats(c["head"], c["body"], c["head_ok"], c["body_ok"])
Fr = feats(np.where(c["head_ok"], c["head_cam"], 0), np.where(c["body_ok"], c["body_cam"], 0), c["head_ok"], c["body_ok"])  # raw camera yaw, no rotation (control)
def split_feats(F, s):
    r, p, y = target_nodes(store, sp[s]); return F[r, p], y
y = {s: split_feats(Fw, s)[1] for s in ("train", "dev", "test")}
res = {}; rng = np.random.default_rng(0)
for fw in ("stars", "hybrid"):
    for seed in range(3):
        run = f"{fw}_lidar_m_s{seed}"; lat = np.load(OUT / run / "latents.npz"); out = {}
        for name, FF in (("latent", None), ("+cues", Fw), ("+raw_cues", Fr), ("+shuffled_cues", Fw), ("cues_only", Fw), ("cues_only_nofrac", Fw), ("+cues_nofrac", Fw)):
            X = {}
            for s in ("train", "dev", "test"):
                f = split_feats(Fw if FF is None else FF, s)[0]
                if name == "+shuffled_cues": f = f[rng.permutation(len(f))]
                if name.endswith("nofrac"): f = f[:, :10]
                X[s] = lat[s] if FF is None else (f if name.startswith("cues_only") else np.concatenate([lat[s], f], 1))
            mu, sd = X["train"].mean(0), X["train"].std(0) + 1e-6; X = {k: (v - mu) / sd for k, v in X.items()}
            preds = [probe_predict(fit_probe(X["train"], y["train"], X["dev"], y["dev"], seed=h)[0], X["test"]) for h in range(3)]
            out[name] = float(np.mean([metrics(y["test"], p)["macro_F1_3"] for p in preds]))
        res[run] = out; print(run, {k: round(v, 3) for k, v in out.items()})
# restructure: mean over 3 encoder seeds per framework
summary = {fw: {k: float(np.mean([res[f"{fw}_lidar_m_s{s}"][k] for s in range(3)])) for k in res["stars_lidar_m_s0"]} for fw in ("stars", "hybrid")}
diff = {fw: {k: [float(res[f"{fw}_lidar_m_s{s}"][k] - res[f"{fw}_lidar_m_s{s}"]["latent"]) for s in range(3)] for k in ("+cues", "+raw_cues", "+shuffled_cues", "+cues_nofrac")} for fw in ("stars", "hybrid")}
json.dump({"per_run": res, "mean_over_3_encoder_seeds": summary, "gain_vs_latent_per_encoder_seed": diff}, open(WS / "scand-hst/reports/cue_probe.json", "w"), indent=1)
print(json.dumps(summary, indent=1)); print(json.dumps(diff))
