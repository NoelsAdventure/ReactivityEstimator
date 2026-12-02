"""Human -> robot (avoid vs rest) comparison across encoder families, 3 encoder seeds each, same linear probe (rule-v2 labels on the STARS windows, dev picks the epoch, 3 head seeds) scored on the 117 human-labelled lidar
people (q_person_action avoid, 14 positives): STARS | hybrid | hybrid + skeleton input | hybrid + skeleton + cue pretraining target | hybrid motion-only + the same cue target (control), and cue FEATURES (head/body direction relative to
walking direction and to the robot, 10 values, no visibility fractions) appended to the STARS and hybrid latents, real versus shuffled across people (null), plus cues alone. AUROC with clip-bootstrap intervals; paired differences against hybrid.
Usage: HUM_DEVICE=cuda CUDA_VISIBLE_DEVICES=2 S2_STORE=.. S2_OUT=.. python stage2/hum_person_cues.py  -> humanlabel/person_cues.json"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from common import OUT, WS
import hum_eval as H, hum_arms as A

B = WS / "datasets/scand_stars_aligned"; wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
store, sp, Y, R = H.store(); ytr, ydv, yh = Y["person"]["train"], Y["person"]["dev"], H.Y_H["person"]; SETS = {"STARS": "stars_lidar_m", "hybrid": "hybrid_lidar_m", "hybrid + skeleton input": "hybrid_lidar_ms", "hybrid + skeleton + cue target": "hybrid_lidar_msc", "hybrid + head yaw input": "hybrid_lidar_mh", "hybrid + skeleton + head yaw input": "hybrid_lidar_msh", "hybrid motion-only + cue target (control)": "hybrid_lidar_mc"}


def cue_feats(head, body, hok, bok, pos, rob):
    hd = pos[..., 2]; xy = pos[..., :2]; bearing = np.arctan2((rob[..., :2] - xy)[..., 1], (rob[..., :2] - xy)[..., 0]); F = np.zeros(head.shape[:2] + (10,), np.float32)
    def circ(delta, ok, k):
        n = ok.sum(-1); F[..., k] = np.where(ok, np.cos(delta), 0).sum(-1) / np.maximum(n, 1); F[..., k + 1] = np.where(ok, np.sin(delta), 0).sum(-1) / np.maximum(n, 1)
    circ(wrap(body - hd), bok, 0); circ(wrap(head - hd), hok, 2); circ(wrap(head - body), hok & bok, 4); circ(wrap(head - bearing), hok, 6); circ(wrap(body - bearing), bok, 8); return F


def cues():
    c = np.load(B / "v1_stage2b/cues_lidar.npz"); F = cue_feats(c["head"], c["body"], c["head_ok"], c["body_ok"], store["pos"], store["robot"][:, None]); tr = {k: F[R[k][0], R[k][1]] for k in ("train", "dev")}
    m = pd.read_csv(H.D / "people_robot.csv"); z = np.load(H.D / "sns_test_v1.npz"); E = len(z["robot"]); src = np.rint(np.arange(20) * 9 / 19).astype(int); hh, bb = np.full((E, 21, 20), np.nan, np.float32), np.full((E, 21, 20), np.nan, np.float32)
    for q in m.itertuples():
        f = np.load(B / f"v0_pilot/sns_all/features/{q.clip}.npz", allow_pickle=True); pi = [str(x) for x in f["person_ids"]].index(str(q.person)); rh = z["robot"][q.episode, :, 2]
        for row in range(20):
            s_ = src[row]
            if f["track_present"][pi, s_] and f["head_valid"][pi, s_]: hh[q.episode, q.slot, row] = wrap(f["head_yaw_camera"][pi, s_] - np.pi / 2 + rh[row])
            if f["track_present"][pi, s_] and f["body_valid"][pi, s_]: bb[q.episode, q.slot, row] = wrap(f["body_yaw_camera"][pi, s_] - np.pi / 2 + rh[row])
    Fh = cue_feats(np.nan_to_num(hh), np.nan_to_num(bb), np.isfinite(hh), np.isfinite(bb), z["pos"], z["robot"][:, None])[m.episode.values, m.slot.values]
    mu, sd = tr["train"].mean(0), tr["train"].std(0) + 1e-6; return {"train": (tr["train"] - mu) / sd, "dev": (tr["dev"] - mu) / sd, "human": (Fh - mu) / sd}


def fit_probs(runs, F=None, shuffle=False, only_cues=False, rng=None):
    out = []
    for run in runs:
        lat = np.load(OUT / run / "latents.npz"); hl = np.load(OUT / run / "human_latents.npy"); xt, xd, xh = lat["train"], lat["dev"], hl
        if F is not None:
            f = {k: v.copy() for k, v in F.items()}
            if shuffle:
                for k in f: f[k] = f[k][rng.permutation(len(f[k]))]
            xt, xd, xh = (f["train"], f["dev"], f["human"]) if only_cues else (np.concatenate([xt, f["train"]], 1), np.concatenate([xd, f["dev"]], 1), np.concatenate([xh, f["human"]], 1))
        mu, sd = xt.mean(0), xt.std(0) + 1e-6; xt, xd, xh = [(a - mu) / sd for a in (xt, xd, xh)]
        out.append(np.mean([A.probs(A.train_head("person", xt, A.onehot(ytr, 2), xd, ydv, seed=h)[0], xh) for h in range(3)], 0))
    return out


def main():
    F = cues(); rng = np.random.default_rng(0); res = {}; P = {}
    def add(name, plist):
        sc = [H.score("person", yh, p) for p in plist]; ens = np.mean(plist, 0); P[name] = ens; e = H.score("person", yh, ens)
        res[name] = {"auroc_per_encoder_seed": [s["AUROC"] for s in sc], "auroc_mean": float(np.mean([s["AUROC"] for s in sc])), "auroc_ens3": e["AUROC"], "auroc_ens3_ci": H.boot_ci("person", yh, ens, "AUROC"), "avoid_F1_ens3": e["avoid_F1"], "bal_acc_ens3": e["bal_acc"]}
        print(f"{name:52s} AUROC mean {res[name]['auroc_mean']:.3f} seeds {[round(x, 3) for x in res[name]['auroc_per_encoder_seed']]} ens3 {e['AUROC']:.3f} {[round(x, 2) for x in res[name]['auroc_ens3_ci']]}", flush=True)
    for nm, tag in SETS.items(): add(nm, fit_probs([f"{tag}_s{i}" for i in range(3)]))
    for nm, tag in (("STARS", "stars_lidar_m"), ("hybrid", "hybrid_lidar_m")):
        runs = [f"{tag}_s{i}" for i in range(3)]
        add(f"{nm} + cue features", fit_probs(runs, F)); add(f"{nm} + cue features SHUFFLED across people", fit_probs(runs, F, shuffle=True, rng=rng))
    add("cue features alone", fit_probs([f"hybrid_lidar_m_s{i}" for i in range(3)], F, only_cues=True))
    base = P["hybrid"]; res["_paired_vs_hybrid_ens3"] = {}
    for n, p in P.items():
        d = [H.score("person", yh[ix], p[ix])["AUROC"] - H.score("person", yh[ix], base[ix])["AUROC"] for ix in H._B]; d = [x for x in d if np.isfinite(x)]
        res["_paired_vs_hybrid_ens3"][n] = [float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    res["_support"] = np.bincount(yh).tolist(); (OUT / "humanlabel" / "person_cues.json").write_text(json.dumps(res, indent=1)); print("support", res["_support"])
    print({n: (round(v[0], 3), [round(v[1], 2), round(v[2], 2)]) for n, v in res["_paired_vs_hybrid_ens3"].items()})


if __name__ == "__main__":
    main()
