"""Does the SCAND matching hurt? Human-label protocols on SNS-NATIVE input (the survey's own person trajectories, windows built from the raw SNS clips, no SCAND matching, released-trajectory 2A encoders) against the
SCAND-matched LiDAR input (2B encoders), same labels (q_robot_action), same protocols as the ablation: P3 probe trained on STARS labels, P2a human-label 5-fold CV grouped by recording, P2b one fixed sha256-ordered 60/20/20
recording split (probe = common.fit_probe, 3 head seeds). Scores are macro F1 over avoid/follow/not_consider (F1_3) on (a) all people of each source and (b) the people present in BOTH sources (pooled predictions of each source's own
full run). Bootstrap over clips. Usage: python stage2/sns_native_eval.py -> v1_stage2/stage2a/sns_test/native_eval.json"""
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from common import WS, fit_probe, load_store, metrics, probe_predict, split_indices, target_nodes

D2A = WS / "datasets/scand_stars_aligned/v1_stage2/stage2a"; D2B = WS / "datasets/scand_stars_aligned/v1_stage2b/stage2b"; SEEDS = (0, 1, 2)
fit = lambda *a, **k: fit_probe(*a, device="cpu", **k); pred = lambda lin, x: probe_predict(lin, x, device="cpu")
f3 = lambda y, p: metrics(y, p)["macro_F1_3"]


def folds(recs):
    ur = np.array(sorted(np.unique(recs))); out = []
    for i in range(5):
        te = ur[i::5]; rest = np.array([r for r in ur if r not in te]); dv = rest[::4]; m_te, m_dv = np.isin(recs, te), np.isin(recs, dv); out.append((np.where(~m_te & ~m_dv)[0], np.where(m_dv)[0], np.where(m_te)[0]))
    return out


def fixed_split(recs):
    order = sorted(np.unique(recs), key=lambda r: hashlib.sha256(str(r).encode()).hexdigest()); k = len(order)
    g = {r: ("train" if i < round(.6 * k) else "dev" if i < round(.8 * k) else "test") for i, r in enumerate(order)}; a = np.array([g[r] for r in recs]); return [np.where(a == s)[0] for s in ("train", "dev", "test")]


def run_source(H, y, recs, Xtr, ytr, Xdv, ydv):
    """returns {'P3': [pred per seed], 'P2a': [pooled pred per seed], 'P2b': (test idx, [pred per seed])}"""
    out = {"P3": [pred(fit(Xtr, ytr, Xdv, ydv, seed=s)[0], H) for s in SEEDS]}; pooled = {s: np.full(len(y), -1) for s in SEEDS}
    for tr, dv, te in folds(recs):
        for s in SEEDS: pooled[s][te] = pred(fit(H[tr], y[tr], H[dv], y[dv], seed=s)[0], H[te])
    out["P2a"] = [pooled[s] for s in SEEDS]; tr, dv, te = fixed_split(recs); out["P2b"] = (te, [pred(fit(H[tr], y[tr], H[dv], y[dv], seed=s)[0], H[te]) for s in SEEDS]); return out


def boot(clips, fn, n=1000):
    uc = np.unique(clips); rng = np.random.default_rng(0); v = []
    for _ in range(n):
        ix = np.concatenate([np.where(clips == c)[0] for c in rng.choice(uc, len(uc))]); v.append(fn(ix))
    v = [x for x in v if np.isfinite(x)]; return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def summarize(res, y, clips, subset=None):
    """per protocol: mean over head seeds of F1_3 (on `subset` indices if given) and a clip-bootstrap interval of the seed-averaged score"""
    o = {}
    for k in ("P3", "P2a", "P2b"):
        if k == "P2b": te, P = res[k]
        else: te, P = np.arange(len(y)), res[k]
        idx = te if subset is None else np.intersect1d(te, subset); 
        if len(idx) == 0: o[k] = None; continue
        pos = {int(i): j for j, i in enumerate(te)}; sel = np.array([pos[int(i)] for i in idx]); yy, cc = y[idx], clips[idx]
        o[k] = {"F1_3": float(np.mean([f3(yy, p[sel]) for p in P])), "n": int(len(idx)), "ci": boot(cc, lambda ix: float(np.mean([f3(yy[ix], p[sel][ix]) for p in P])))}
    return o


def main():
    nat = pd.read_csv(D2A / "sns_test/people.csv"); lid = pd.read_csv(D2B / "sns_lidar/people_robot.csv"); yn, yl = nat.label.values.astype(int), lid.label.values.astype(int)
    key = lambda df: list(zip(df["clip"], df.person)); kn, kl = key(nat), key(lid); both = set(kn) & set(kl); sub_n = np.array([i for i, k in enumerate(kn) if k in both]); sub_l = np.array([i for i, k in enumerate(kl) if k in both]); print("native", len(nat), "lidar", len(lid), "in both", len(both))
    st = load_store(); sp = split_indices(st); ytr = target_nodes(st, sp["train"])[2]; ydv = target_nodes(st, sp["dev"])[2]   # 2A store: released STARS labels
    out = {"support_native": np.bincount(yn, minlength=5).tolist(), "support_lidar": np.bincount(yl, minlength=5).tolist(), "n_overlap": len(both), "rows": {}}
    lat = np.load(D2A / "stars_release_m_s0/latents.npz"); H = np.load(D2A / "sns_test/latents_stars.npy"); r = run_source(H, yn, nat.recording.values, lat["train"], ytr, lat["dev"], ydv)
    out["rows"]["native | STARS (2A, seed 0)"] = {"all": summarize(r, yn, nat["clip"].values), "overlap": summarize(r, yn, nat["clip"].values, sub_n)}; print("native stars done", flush=True)
    lat = np.load(D2A / "hybrid_release_m_s0/latents.npz")
    for nm, f in (("physical time", "latents_hybrid.npy"), ("train-grid time", "latents_hybrid_traingrid.npy")):
        H = np.load(D2A / "sns_test" / f); r = run_source(H, yn, nat.recording.values, lat["train"], ytr, lat["dev"], ydv); out["rows"][f"native | hybrid (2A, seed 0, {nm})"] = {"all": summarize(r, yn, nat["clip"].values), "overlap": summarize(r, yn, nat["clip"].values, sub_n)}
    print("native hybrid done", flush=True)
    sl = load_store.__globals__["STORE"]  # unused; lidar labels come from the 2B store below
    import os; os.environ["S2_STORE"] = str(WS / "datasets/scand_stars_aligned/v1_stage2b/stage2_v1.npz")
    import importlib, common; importlib.reload(common); st2 = common.load_store(); sp2 = common.split_indices(st2); ytr2 = common.target_nodes(st2, sp2["train"])[2]; ydv2 = common.target_nodes(st2, sp2["dev"])[2]
    for fw in ("stars", "hybrid"):
        per = []
        for s in range(3):
            run = f"{fw}_lidar_m_s{s}"; lat = np.load(D2B / run / "latents.npz"); H = np.load(D2B / run / "human_latents.npy"); r = run_source(H, yl, lid.recording.values, lat["train"], ytr2, lat["dev"], ydv2)
            per.append({"all": summarize(r, yl, lid["clip"].values), "overlap": summarize(r, yl, lid["clip"].values, sub_l)}); print(run, "done", flush=True)
        out["rows"][f"SCAND-matched lidar | {fw} (2B, seeds 0-2)"] = {"per_seed": per}
    (D2A / "sns_test/native_eval.json").write_text(json.dumps(out, indent=1)); print("wrote native_eval.json")


if __name__ == "__main__":
    main()
