"""Metric tables for the zero-shot report. PYTHONPATH=src python -m scand_hst.mt.summarize"""
import json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
import os
OUT = Path(os.environ.get("MT_DIR", ROOT.parent / "datasets" / "scand_stars_aligned" / "v1_mt"))
H = {1: 4, 2: 9, 3: 14, 4: 19}
def rec_boot(vals, rec, n=1000, seed=0):
    rng = np.random.default_rng(seed); u = np.unique(rec); s = np.array([vals[rec == r].sum() for r in u]); c = np.array([(rec == r).sum() for r in u])
    b = [s[i].sum() / c[i].sum() for i in (rng.integers(0, len(u), len(u)) for _ in range(n))]
    return np.percentile(b, [2.5, 97.5])
def main():
    z = np.load(OUT / "windows.npz"); tg = z["target"]
    res = {}
    for split in ("test", "all"):
        rows = {}
        for model in ("pretrain", "ft_nba"):
            m = np.load(OUT / f"metrics_{model}.npz"); sel = (m["split"] == "test") if split == "test" else np.ones(len(m["rec"]), bool)
            rec = m["rec"][sel]
            for name, key in (("oracle best-of-20 (hyp. chosen with GT)", "oracle_err_t"), ("mean of 20 hyps", "mean_err_t"), ("head 0", "head0_err_t"), ("median of 20 hyps", "median_err_t")):
                e = m[key][sel]; rows[f"{model}: {name}"] = {"ADE": float(e.mean()), "FDE": float(e[:, -1].mean()), **{f"err@{s}s": float(e[:, i].mean()) for s, i in H.items()}}
            rows[f"{model}: oracle minADE20 (official def.)"] = {"ADE": float(m["oracle_ade"][sel].mean()), "FDE": float(m["oracle_fde"][sel].mean()), "ADE_ci95_rec_bootstrap": rec_boot(m["oracle_ade"][sel], rec).tolist()}
            if model == "pretrain":
                for name, key in (("constant velocity (last 0.8 s)", "cv_err_t"), ("zero velocity", "zv_err_t")):
                    e = m[key][sel]; rows[name] = {"ADE": float(e.mean()), "FDE": float(e[:, -1].mean()), **{f"err@{s}s": float(e[:, i].mean()) for s, i in H.items()}}
                    rows[name]["ADE_ci95_rec_bootstrap"] = rec_boot(e.mean(1), rec).tolist()
        sl = sel
        gt = tg[sl] if split == "all" else tg[m["split"] == "test"]
        d = np.linalg.norm(np.diff(gt[:, 9:], axis=1), axis=-1)
        path = {s: np.cumsum(d, 1)[:, i - 1] for s, i in ((1, 5), (2, 10), (3, 15), (4, 20))}
        net = {s: np.linalg.norm(gt[:, 9 + i] - gt[:, 9], axis=-1) for s, i in ((1, 5), (2, 10), (3, 15), (4, 20))}
        q = lambda a: np.percentile(a, [10, 25, 50, 75, 90]).round(2).tolist()
        res[split] = {"windows": int(len(gt)), "tracks": int(len(set(zip(z['rec'][sl] if split=='all' else z['rec'][m['split']=='test'], z['track'][sl] if split=='all' else z['track'][m['split']=='test'])))),
                      "recordings": int(len(set((z['rec'] if split=='all' else z['rec'][m['split']=='test']).tolist()))), "rows": rows,
                      "gt_path_quantiles_p10_25_50_75_90": {f"{s}s": q(v) for s, v in path.items()}, "gt_net_quantiles_p10_25_50_75_90": {f"{s}s": q(v) for s, v in net.items()}}
        if split == "test":
            fr = lambda e: float((m["oracle_ade"][sel] < m["cv_err_t"][sel].mean(1)).mean()) if False else None
    for model in ("pretrain", "ft_nba"):
        res[f"latency_{model}"] = json.loads((OUT / f"eval_meta_{model}.json").read_text())["latency_ms_per_window"]
    # fraction of test windows where oracle best-of-20 beats CV
    m = np.load(OUT / "metrics_pretrain.npz"); t = m["split"] == "test"
    res["frac_test_windows_oracle_beats_cv"] = float((m["oracle_ade"][t] < m["cv_err_t"][t].mean(1)).mean())
    res["by_k_neighbours_test_oracle_ade"] = {int(k): float(m["oracle_ade"][t & (m["k"] == k)].mean()) for k in range(6)}
    res["by_k_neighbours_test_cv_ade"] = {int(k): float(m["cv_err_t"][t & (m["k"] == k)].mean()) for k in range(6)}
    (OUT / "summary.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
main()
