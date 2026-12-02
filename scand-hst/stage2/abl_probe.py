"""Ablation probes, robot->human (5-class STARS labels), 100% of the training labels only. Encoders are frozen and untouched.
Protocols (per run dir): P1 heuristic->heuristic (train/dev/test of the controlled split of the store); P2a human->human, 5-fold CV grouped by recording;
P2b human->human, fixed sha256-ordered recording-grouped 60/20/20 split; P3 heuristic->human (train+dev on STARS labels, test = SNS q_robot_action argmax).
Headline F1_3 = macro F1 over avoid/follow/not_consider. Human tests: bootstrap over clips (1,000 resamples). Three head seeds, metrics averaged.
Usage: S2_STORE=.. S2_OUT=.. python stage2/abl_probe.py <run_dir_name> [...]   -> <run>/abl_rh.json"""
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from common import OUT, fit_probe, load_store, metrics, probe_predict, split_indices, target_nodes
store = load_store(); sp = split_indices(store); Y = {s: target_nodes(store, sp[s])[2] for s in ("train", "dev", "test")}
meta = pd.read_csv(OUT / "sns_lidar/people_robot.csv"); yh = meta.label.values; clips = meta["clip"].values; recs = meta.recording.values
uc = np.unique(clips); rng = np.random.default_rng(0); BIDX = [np.concatenate([np.where(clips == c)[0] for c in rng.choice(uc, len(uc))]) for _ in range(1000)]
SEEDS = (0, 1, 2)

def summ(y, preds):  # preds: seeds x n
    ms = [metrics(y, p) for p in preds]
    return {"F1_3": float(np.mean([m["macro_F1_3"] for m in ms])), "acc": float(np.mean([m["accuracy"] for m in ms])), "n": int(len(y)), "support": ms[0]["support"],
            "per_class_f1": {c: float(np.mean([m["per_class"][c]["f1"] for m in ms])) for c in ms[0]["per_class"]}}
def boot_ci(y, preds, ix_list):
    v = [np.mean([metrics(y[ix], p[ix])["macro_F1_3"] for p in preds]) for ix in ix_list]; return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

def run_one(run):
    d = OUT / run; lat = np.load(d / "latents.npz"); hl = np.load(d / "human_latents.npy"); res = {}
    heads = {}; ptest = []; phum = []
    for s in SEEDS:
        lin, dev_f1 = fit_probe(lat["train"], Y["train"], lat["dev"], Y["dev"], seed=s); heads[s] = lin
        ptest.append(probe_predict(lin, lat["test"])); phum.append(probe_predict(lin, hl))
    res["P1"] = summ(Y["test"], ptest); res["P1"]["ci"] = None
    res["P3"] = summ(yh, phum); res["P3"]["ci"] = boot_ci(yh, phum, BIDX)
    # P2b fixed split
    ordr = sorted(np.unique(recs), key=lambda r: hashlib.sha256(str(r).encode()).hexdigest()); k = len(ordr)  # fixed recording-grouped 60/20/20 split
    grp = {r: ("train" if i < round(.6 * k) else "dev" if i < round(.8 * k) else "test") for i, r in enumerate(ordr)}; g = np.array([grp[r] for r in recs])
    tr, dv, te = [np.where(g == s)[0] for s in ("train", "dev", "test")]
    if len(tr) and len(dv) and len(te):
        pp = [probe_predict(fit_probe(hl[tr], yh[tr], hl[dv], yh[dv], seed=s)[0], hl[te]) for s in SEEDS]
        sub = [np.concatenate([np.where(clips[te] == c)[0] for c in np.random.default_rng(i).choice(np.unique(clips[te]), len(np.unique(clips[te])))]) for i in range(1000)]
        res["P2b"] = summ(yh[te], pp); res["P2b"]["ci"] = boot_ci(yh[te], pp, sub); res["P2b"]["sizes"] = [len(tr), len(dv), len(te)]
    # P2a grouped 5-fold CV by recording, inner val = every 4th remaining recording; predictions pooled
    ur = np.array(sorted(np.unique(recs))); folds = [ur[i::5] for i in range(5)]; pooled = {s: np.full(len(yh), -1) for s in SEEDS}
    for f in folds:
        te = np.isin(recs, f); rest = np.array([r for r in ur if r not in f]); dvr = rest[::4]; dv = np.isin(recs, dvr); tr = ~te & ~dv
        for s in SEEDS: pooled[s][te] = probe_predict(fit_probe(hl[tr], yh[tr], hl[dv], yh[dv], seed=s)[0], hl[te])
    pp = [pooled[s] for s in SEEDS]; res["P2a"] = summ(yh, pp); res["P2a"]["ci"] = boot_ci(yh, pp, BIDX)
    (d / "abl_rh.json").write_text(json.dumps(res, indent=1)); return res

if __name__ == "__main__":
    for r in sys.argv[1:]:
        o = run_one(r); print(r, {k: (round(v["F1_3"], 3), round(v["acc"], 3)) for k, v in o.items()})
