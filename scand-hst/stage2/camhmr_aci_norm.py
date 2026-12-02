"""Per-person forecast radius: normalised (locally adaptive) ACI on the camera+HMR2 HST stream, then the radius of every store person.

Difficulty sigma (known at forecast time, same definition on both streams), fitted per horizon on store-TRAIN recordings only:
    log(err + 0.02) ~ b0 + b1*log(spread_h + 0.01) + b2*speed + b3*log(dist)        (ordinary least squares)
    sigma_h = exp(fitted value), clipped to [0.02, 50] m
  spread_h = probability-weighted RMS distance of HST's modes from their mean at horizon h (camhmr_hst_export.py / hst_store_spread.py);
  speed = person displacement over the last ~1 s of history / elapsed time; dist = person-robot distance at forecast time.
ACI on the normalised score s = err / sigma (quantile-tracking form, 90% target, pointwise per horizon, one state per recording and horizon,
delayed feedback, reset per recording); initial value = split-conformal quantile of s on TRAIN recordings; gamma chosen on DEV from
[0.001, 0.003, 0.01, 0.03, 0.1]; TEST only replayed. Issued radius = q(t) * sigma(person).
Store lookup: q = the recording's state at the store's last observed row (only feedback that has arrived), x sigma from the store person's own
spread / speed / distance. No feedback yet -> initial q (cold_norm).
Output: v1_stage2_fc/aci_radii_norm.npz (q_norm [E,21,12] m, cold_norm [E,21], sigma [E,21,12]) and reports/camhmr_aci_norm_summary.json
(test coverage overall and by sigma tercile, compared with the plain pooled ACI; rank correlation of sigma with the error).
Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; python stage2/camhmr_aci_norm.py"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

WS = Path(__file__).resolve().parents[2]; B = WS / "datasets/scand_stars_aligned"; R0 = WS / "scand-hst/reports"
ALPHA = 0.10; GRID = [0.001, 0.003, 0.01, 0.03, 0.1]

z = np.load(B / "v1_stage2/camhmr_aci/forecasts.npz"); rec, spl, tiss, err, d, spr, hist = z["rec"], z["split"], z["t_issue_ns"], z["err"], z["dist"], z["spread"], z["hist"]
H = z["horizons_s"]; NH = len(H); V = np.isfinite(err); N = len(err)


def cam_speed(h):   # h [N,7,2] at 3 Hz, last = now; displacement over the last 1 s (3 samples) or the earliest valid sample
    out = np.zeros(len(h), np.float32)
    for i in range(len(h)):
        ok = np.where(np.isfinite(h[i, :, 0]))[0]; j = max([k for k in ok if k <= 3], default=ok[0]); dt = (6 - j) / 3
        out[i] = np.linalg.norm(h[i, 6] - h[i, j]) / dt if dt > 0 else 0.0
    return out


def feats(sp_h, speed, dist):
    return np.stack([np.ones_like(speed), np.log(sp_h + 0.01), speed, np.log(np.maximum(dist, 0.3))], -1)


spd = cam_speed(hist); TR = spl == "train"; BETA = []; SIG = np.zeros_like(err)
for h in range(NH):
    m = TR & V[:, h]; X = feats(spr[m, h], spd[m], d[m]); b = np.linalg.lstsq(X, np.log(err[m, h] + 0.02), rcond=None)[0]; BETA.append(b)
    SIG[:, h] = np.clip(np.exp(feats(spr[:, h], spd, d) @ b), 0.02, 50)
S = err / SIG


def cq(e):
    n = len(e); k = int(np.ceil((n + 1) * (1 - ALPHA))); return float(np.sort(e)[min(k, n) - 1])


Q0 = np.array([cq(S[TR & V[:, h], h]) for h in range(NH)])


def replay(mask, h, gamma, log=False):
    q_iss = np.full(N, np.nan); m = mask & V[:, h]; logs = {}
    for r in np.unique(rec[m]):
        ix = np.where(m & (rec == r))[0]; st = Q0[h]; L = []
        for t, k, i in sorted([(tiss[i], 1, i) for i in ix] + [(tiss[i] + int(round(H[h] * 1e9)), 0, i) for i in ix]):
            if k == 1: q_iss[i] = st
            else:
                st = max(0.0, st + gamma * (float(S[i, h] > q_iss[i]) - ALPHA))
                if log: L.append((t, st))
        if log: logs[int(r)] = np.array(L) if L else np.zeros((0, 2))
    return q_iss, logs


GAM, QI, LOGS = [], [], []
for h in range(NH):
    DV = (spl == "dev") & V[:, h]; best = None
    for gm in GRID:
        q, _ = replay(spl == "dev", h, gm); c = (S[DV, h] <= q[DV]).mean(); key = (round(abs(c - 0.9), 3), float(np.mean(q[DV] * SIG[DV, h])))
        if best is None or key < best[0]: best = (key, gm)
    GAM.append(best[1]); q, L = replay(np.ones(N, bool), h, best[1], log=True); QI.append(q); LOGS.append(L)
RAD = np.stack([QI[h] * SIG[:, h] for h in range(NH)], 1)

# plain pooled ACI radii from the existing run, for the per-sigma-tercile comparison (same forecasts)
summ = {"beta_per_horizon [1, log spread, speed, log dist]": np.round(BETA, 3).tolist(), "gamma": GAM, "initial_q": Q0.round(3).tolist(), "horizons_s": H.round(3).tolist()}
te = spl == "test"; summ["test"] = {}
for h in range(NH):
    m = te & V[:, h]; t3 = np.quantile(SIG[m, h], [1 / 3, 2 / 3]); grp = np.digitize(SIG[m, h], t3)
    cov = err[m, h] <= RAD[m, h]; qfix = cq(err[TR & V[:, h], h]); covf = err[m, h] <= qfix
    summ.setdefault("test_plain_fixed_radius", {})[f"{H[h]:.2f}s"] = {"radius": round(qfix, 3), "coverage": round(float(covf.mean()), 3), "coverage_by_sigma_tercile": [round(float(covf[grp == g].mean()), 3) for g in range(3)]}
    summ["test"][f"{H[h]:.2f}s"] = {"n": int(m.sum()), "coverage": round(float(cov.mean()), 3), "coverage_by_sigma_tercile": [round(float(cov[grp == g].mean()), 3) for g in range(3)],
                                   "median_err_by_sigma_tercile": [round(float(np.median(err[m, h][grp == g])), 3) for g in range(3)],
                                   "median_radius_by_sigma_tercile": [round(float(np.median(RAD[m, h][grp == g])), 3) for g in range(3)],
                                   "spearman_sigma_err": round(float(spearmanr(SIG[m, h], err[m, h])[0]), 3), "radius_q10_q90": np.quantile(RAD[m, h], [.1, .9]).round(3).tolist()}

# ---- store ----
Sz = np.load(B / "v1_stage2_fc/stage2_v1.npz"); pv = Sz["person_valid"]; E = len(pv); sp_s = np.load(B / "v1_stage2_fc/forecast_spread.npz")["spread"]
R1 = np.load(B / "v1_stage2_fc/aci_radii.npz"); t_end = R1["t_end_ns"]; sd = R1["dist"]
ts = Sz["t_s"][:, :20].astype(np.float64); pos = Sz["pos"][:, :, :20, :2]; spd_s = np.zeros((E, 21), np.float32)
for e in range(E):
    k = np.where(ts[e] >= ts[e, 19] - 1.0)[0][0]; dt = max(ts[e, 19] - ts[e, k], 1e-3); spd_s[e] = np.linalg.norm(pos[e, :, 19] - pos[e, :, k], axis=-1) / dt
sig_s = np.full((E, 21, NH), np.nan, np.float32); qn = np.full((E, 21, NH), np.nan, np.float32); cold = np.zeros((E, 21), bool)
for h in range(NH):
    sig_s[..., h] = np.clip(np.exp(feats(np.nan_to_num(sp_s[..., h]), np.nan_to_num(spd_s), np.nan_to_num(sd, nan=1.0)) @ BETA[h]), 0.02, 50)
    for e in range(E):
        L = LOGS[h].get(int(Sz["recording"][e]), np.zeros((0, 2))); Lg = L[L[:, 0] <= t_end[e]] if len(L) else L
        qe = Lg[-1, 1] if len(Lg) else Q0[h]; cold[e] |= (len(Lg) == 0) & pv[e]
        qn[e, :, h] = qe * sig_s[e, :, h]
qn[~pv] = np.nan; sig_s[~pv] = np.nan
assert np.isfinite(qn[pv]).all() and (qn[pv] >= 0).all()
np.savez_compressed(B / "v1_stage2_fc/aci_radii_norm.npz", q_norm=qn, cold_norm=cold, sigma=sig_s, horizons_s=H)
summ["store"] = {"people": int(pv.sum()), "cold_share": round(float(cold[pv].mean()), 3), "median_radius_m": np.median(qn[pv], 0).round(3).tolist(),
                 "radius_q10_q90_m": [np.quantile(qn[pv][:, h], [.1, .9]).round(3).tolist() for h in range(NH)],
                 "median_spread_store_vs_camera": [round(float(np.nanmedian(sp_s[pv][:, h])), 3) for h in range(NH)], "median_spread_camera": [round(float(np.median(spr[:, h])), 3) for h in range(NH)],
                 "median_speed_store_vs_camera": [round(float(np.median(spd_s[pv])), 3), round(float(np.median(spd)), 3)]}
json.dump(summ, open(R0 / "camhmr_aci_norm_summary.json", "w"), indent=1)
for h in (0, 2, 5, 8, 11):
    t = summ["test"][f"{H[h]:.2f}s"]; pf = summ["test_plain_fixed_radius"][f"{H[h]:.2f}s"]; print(f"{H[h]:.2f}s test cov {t['coverage']} | by sigma tercile {t['coverage_by_sigma_tercile']} (one fixed radius {pf['radius']} m: {pf['coverage_by_sigma_tercile']}) | radius {t['median_radius_by_sigma_tercile']} | err {t['median_err_by_sigma_tercile']} | rho {t['spearman_sigma_err']}")
print("store", summ["store"])
