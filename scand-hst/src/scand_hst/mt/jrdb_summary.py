"""Summary of the zero-shot (original released weights) Multi-Transmotion run on JRDB; scene-level bootstrap CIs. Output jrdb_summary.json + printed table."""
import json
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parents[4] / "datasets" / "jrdb" / "mt_zero_shot"
z = np.load(D / "windows.npz"); sp = z["split"]; tgt = z["target"]; rec = z["rec"]
net = np.linalg.norm(tgt[:, -1] - tgt[:, 9], axis=-1); path = np.linalg.norm(np.diff(tgt[:, 9:], axis=1), axis=-1).sum(1)
M = {m: np.load(D / f"metrics_{m}.npz") for m in ("pretrain", "ft_nba")}
def boot(v, r, n=1000):
    u = np.unique(r); mu = np.array([v[r == x].mean() for x in u]); w = np.array([(r == x).sum() for x in u]); g = np.random.default_rng(0)
    b = [(mu[i] * w[i]).sum() / w[i].sum() for i in (g.integers(0, len(u), len(u)) for _ in range(n))]; return float(v.mean()), [float(x) for x in np.percentile(b, [2.5, 97.5])]
out = {"windows": {s: int((sp == s).sum()) for s in ("test", "train")}, "scenes_test": int(len(np.unique(rec[sp == "test"]))), "tracks_test": int(len(set(zip(rec[sp == "test"], z["track"][sp == "test"])))), "rows": {}}
subsets = {"all HST-test scenes": sp == "test", "moving (4 s net > 1 m)": (sp == "test") & (net > 1.0), "all 27 sequences": np.ones(len(sp), bool)}
for sn, m in subsets.items():
    r = rec[m]; rows = {}
    for mn, d in M.items():
        rows[f"MT {mn} oracle minADE20"] = boot(d["oracle_ade"][m], r); rows[f"MT {mn} oracle minFDE20"] = boot(d["oracle_fde"][m], r); rows[f"MT {mn} mean-of-20 ADE"] = boot(d["mean_err_t"][m].mean(1), r)
    d = M["pretrain"]; rows["constant velocity ADE"] = boot(d["cv_err_t"][m].mean(1), r); rows["constant velocity FDE"] = boot(d["cv_err_t"][m][:, -1], r)
    rows["zero velocity ADE"] = boot(d["zv_err_t"][m].mean(1), r); rows["zero velocity FDE"] = boot(d["zv_err_t"][m][:, -1], r)
    rows["pretrain oracle err @1/2/3/4 s"] = [float(d["oracle_err_t"][m][:, i].mean()) for i in (4, 9, 14, 19)]
    rows["cv err @1/2/3/4 s"] = [float(d["cv_err_t"][m][:, i].mean()) for i in (4, 9, 14, 19)]
    rows["zv err @1/2/3/4 s"] = [float(d["zv_err_t"][m][:, i].mean()) for i in (4, 9, 14, 19)]
    rows["windows"] = int(m.sum()); out["rows"][sn] = rows
    print("==", sn, m.sum())
    for k, v in rows.items():
        print(f"  {k:36s}", (f"{v[0]:.3f} [{v[1][0]:.3f}, {v[1][1]:.3f}]" if isinstance(v, tuple) or (isinstance(v, list) and len(v) == 2 and isinstance(v[1], list)) else (np.round(v, 3).tolist() if isinstance(v, list) else v)))
out["gt_quantiles_test"] = {"path_4s_p10_50_90": np.percentile(path[sp == "test"], [10, 50, 90]).round(2).tolist(), "net_4s_p10_50_90": np.percentile(net[sp == "test"], [10, 50, 90]).round(2).tolist(), "stationary_share_net_lt_0.5m": float((net[sp == "test"] < 0.5).mean())}
(D / "jrdb_summary.json").write_text(json.dumps(out, indent=1)); print(out["gt_quantiles_test"], out["scenes_test"], out["tracks_test"])
