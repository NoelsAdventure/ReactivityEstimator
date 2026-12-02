"""Radius stream step 3: causal ACI on the camera+HMR2 HST forecast errors (camhmr_hst_export.py), then the issued radius for every person of
the v1_stage2_fc store at its forecast time, per forecast row (k/3 s, k = 1..12).

ACI (quantile-tracking form, 90% target, pointwise per horizon): radius <- max(0, radius + gamma * (miss - 0.10)), applied when the target time
arrives (delayed feedback); each forecast is scored with the radius it was issued with; state resets at each recording.
Two variants: pooled (one state per horizon) and by-dist (one state per horizon and distance group 0-3, 3-5, 5-8, 8-20, 20+ m; HST fails beyond
20 m, so far people get their own, larger radius rather than being dropped).
Initial radii = split-conformal rank ceil((n+1)*0.9) on store-TRAIN recordings; gamma per horizon chosen on store-DEV recordings from
[0.001, 0.003, 0.01, 0.03, 0.1] (coverage closest to 90%, then smaller mean radius). Test recordings are never used for either; they are only
replayed with the frozen settings.
Store lookup: forecast time = time of the store's last observed row (episode_alignment row_t_ns[19]); radius = that recording's ACI state at that
time, using only feedback whose target time is <= the forecast time. No feedback yet -> the initial radius (cold_start = True). Distance =
person-robot at row 19 of the store.
Output: v1_stage2_fc/aci_radii.npz (q_pooled, q_dist [E,21,12] metres; cold_pooled, cold_dist [E,21] bool; dist [E,21]) and
reports/camhmr_aci_summary.json (coverage on the stream by split and horizon).
Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; python stage2/camhmr_aci_radii.py"""
import json
from pathlib import Path
import numpy as np, pandas as pd

WS = Path(__file__).resolve().parents[2]; B = WS / "datasets/scand_stars_aligned"; R0 = WS / "scand-hst/reports"
ALPHA = 0.10; GRID = [0.001, 0.003, 0.01, 0.03, 0.1]; EDGES = np.array([0, 3, 5, 8, 20, 1e9]); G = len(EDGES) - 1
GN = ["0-3", "3-5", "5-8", "8-20", "20+"]

z = np.load(B / "v1_stage2/camhmr_aci/forecasts.npz"); rec, spl, tiss, err, d = z["rec"], z["split"], z["t_issue_ns"], z["err"], z["dist"]
H = z["horizons_s"]; NH = len(H); V = np.isfinite(err); grp = np.digitize(d, EDGES) - 1


def cq(e):
    n = len(e); k = int(np.ceil((n + 1) * (1 - ALPHA)))
    if n == 0: return np.nan
    return float(np.sort(e)[min(k, n) - 1])


TR = spl == "train"
Q0 = {"pooled": np.array([[cq(err[TR & V[:, h], h])] * G for h in range(NH)]),
      "dist": np.array([[cq(err[TR & V[:, h] & (grp == g), h]) for g in range(G)] for h in range(NH)])}   # [NH, G]
for kind in Q0:
    bad = ~np.isfinite(Q0[kind]) | (Q0[kind] <= 0)
    if bad.any(): raise SystemExit(f"{kind}: empty or zero calibration radius at {np.argwhere(bad)}")


def replay(mask, h, gamma, kind, log=False):
    """Returns the issued radius for each forecast in mask (NaN elsewhere) and, if log, per recording the update log (t_ns, group, radius after)."""
    q_iss = np.full(len(err), np.nan); m = mask & V[:, h]; logs = {}
    for r in np.unique(rec[m]):
        ix = np.where(m & (rec == r))[0]; st = Q0[kind][h].copy(); L = []
        ev = sorted([(tiss[i], 1, i) for i in ix] + [(tiss[i] + int(round(H[h] * 1e9)), 0, i) for i in ix])   # at equal times feedback (0) is applied before issuing (1)
        for t, k, i in ev:
            g = grp[i] if kind == "dist" else 0
            if k == 1: q_iss[i] = st[g]
            else:
                st[g] = max(0.0, st[g] + gamma * (float(err[i, h] > q_iss[i]) - ALPHA))
                if log: L.append((t, g, st[g]))
        if log: logs[int(r)] = np.array(L) if L else np.zeros((0, 3))
    return q_iss, logs


GAM, LOGS, QI = {}, {}, {}
for kind in ("pooled", "dist"):
    for h in range(NH):
        best = None; DV = (spl == "dev") & V[:, h]
        for gm in GRID:
            q, _ = replay(spl == "dev", h, gm, kind)
            cs = [(err[DV & (grp == g), h] <= q[DV & (grp == g)]).mean() for g in range(G) if (DV & (grp == g)).sum() >= 20] if kind == "dist" else [(err[DV, h] <= q[DV]).mean()]
            key = (round(max(abs(c - 0.9) for c in cs), 3), float(np.nanmean(q[DV])))
            if best is None or key < best[0]: best = (key, gm)
        GAM[(kind, h)] = best[1]
        QI[(kind, h)], LOGS[(kind, h)] = replay(np.ones(len(err), bool), h, best[1], kind, log=True)
    print(kind, "gamma per horizon", [GAM[(kind, h)] for h in range(NH)], flush=True)

summ = {"n_forecasts": {s: int((spl == s).sum()) for s in ("train", "dev", "test")}, "horizons_s": H.round(3).tolist(), "groups_m": GN,
        "initial_radius_m": {k: v.round(3).tolist() for k, v in Q0.items()}, "gamma": {f"{k}_{H[h]:.2f}s": v for (k, h), v in GAM.items()}, "coverage": {}, "median_radius_m": {}, "scored": {}}
for kind in ("pooled", "dist"):
    for s in ("train", "dev", "test"):
        summ["coverage"][f"{kind}_{s}"] = [round(float((err[(spl == s) & V[:, h], h] <= QI[(kind, h)][(spl == s) & V[:, h]]).mean()), 4) for h in range(NH)]
        summ["median_radius_m"][f"{kind}_{s}"] = [round(float(np.median(QI[(kind, h)][(spl == s) & V[:, h]])), 3) for h in range(NH)]
for s in ("train", "dev", "test"): summ["scored"][s] = [int(((spl == s) & V[:, h]).sum()) for h in range(NH)]
summ["coverage_test_dist_by_group"] = {GN[g]: [round(float((err[(spl == "test") & V[:, h] & (grp == g), h] <= QI[("dist", h)][(spl == "test") & V[:, h] & (grp == g)]).mean()), 3) if ((spl == "test") & V[:, h] & (grp == g)).sum() >= 20 else None for h in range(NH)] for g in range(G)}

# ---- store lookup ----
S = np.load(B / "v1_stage2_fc/stage2_v1.npz"); E = len(S["episode"]); pv = S["person_valid"]
al = pd.read_parquet(B / "v1_match/episode_alignment.parquet").set_index("episode").loc[S["episode"]]
t_end = np.array([int(json.loads(x)[19]) if isinstance(x, str) else int(x[19]) for x in al.row_t_ns.values], np.int64)
srec = S["recording"]; sd = np.linalg.norm(S["pos"][:, :, 19, :2] - S["robot"][:, None, 19, :2], axis=-1); sg = np.digitize(np.nan_to_num(sd, nan=0.0), EDGES) - 1
out = {k: np.full((E, 21, NH), np.nan, np.float32) for k in ("q_pooled", "q_dist")}; cold = {k: np.zeros((E, 21), bool) for k in ("cold_pooled", "cold_dist")}
for kind, qk, ck in (("pooled", "q_pooled", "cold_pooled"), ("dist", "q_dist", "cold_dist")):
    for h in range(NH):
        for e in range(E):
            L = LOGS[(kind, h)].get(int(srec[e]), np.zeros((0, 3)))
            for a in np.where(pv[e])[0]:
                g = sg[e, a] if kind == "dist" else 0; Lg = L[(L[:, 1] == g) & (L[:, 0] <= t_end[e])] if len(L) else L
                if len(Lg): out[qk][e, a, h] = Lg[-1, 2]
                else: out[qk][e, a, h] = Q0[kind][h, g]; cold[ck][e, a] |= True
assert np.isfinite(out["q_pooled"][pv]).all() and (out["q_pooled"][pv] >= 0).all() and np.isfinite(out["q_dist"][pv]).all()
np.savez_compressed(B / "v1_stage2_fc/aci_radii.npz", **out, **cold, dist=sd.astype(np.float32), t_end_ns=t_end, horizons_s=H)
summ["store"] = {"people": int(pv.sum()), "cold_start_share": {k: round(float(v[pv].mean()), 3) for k, v in cold.items()},
                 "median_radius_m": {k: np.median(v[pv], 0).round(3).tolist() for k, v in out.items()},
                 "within_horizon_spread_q10_q90_m": {k: [np.quantile(v[pv][:, h], [.1, .9]).round(3).tolist() for h in range(NH)] for k, v in out.items()}}
json.dump(summ, open(R0 / "camhmr_aci_summary.json", "w"), indent=1)
print(json.dumps({k: summ[k] for k in ("n_forecasts", "coverage", "median_radius_m", "store")}, indent=0)[:3000])
