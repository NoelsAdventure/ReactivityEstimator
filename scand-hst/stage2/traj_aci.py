"""Step 2-3 of trajectory ACI: calibrated uncertainty radius around the HST most-likely-mode forecast, by person-robot distance at forecast time.
Input: v1_mt/traj_aci_forecasts.npz (traj_aci_export.py). Score = position error ||measured - predicted|| at horizon h (1, 2, 4 s), metres.
Recordings: dev recordings split alternately into CAL (initial / fixed radii) and TUNE (ACI step size); TEST recordings are only evaluated.
Methods (target 90% pointwise coverage per horizon):
  fixed            split-conformal radius q_h from CAL: rank ceil((n+1)*0.9) of the CAL errors
  fixed-by-dist    same, separately per distance group (0-3, 3-5, 5-8, 8+ m)
  ACI              online quantile tracking (Angelopoulos et al. 2023 form of ACI): q <- max(0, q + gamma_h*(miss - 0.1)), started from the fixed radius,
                   reset at each recording; delayed feedback: a forecast issued at t is scored with the radius issued at t, and its error only updates the
                   state at t + h. One state per horizon, shared by all people in the recording.
  ACI-by-dist      same, one state per (horizon, distance group), started from fixed-by-dist.
gamma_h chosen on TUNE from a grid (closest coverage to 90%, then smallest mean radius). Intervals: bootstrap over TEST recordings.
Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; python stage2/traj_aci.py"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
DS = (Path(__file__).resolve().parents[2] / "datasets/scand_stars_aligned/v1_mt"); R0 = Path(__file__).resolve().parent.parent / "reports"
import os
IN = Path(os.environ.get("ACI_IN", DS / "traj_aci_forecasts.npz")); TAG = os.environ.get("ACI_TAG", ""); HMAX = float(os.environ.get("ACI_HMAX", "99"))
z = np.load(IN); HK = np.where(z["horizons_s"] <= HMAX)[0]   # ACI_HMAX drops long horizons (STARS: 2.67 s is reached by only 41% of people)
rec, spl, tiss, err, d, y = z["rec"], z["split"], z["t_issue_ns"], z["err"][:, HK], z["dist"], z["avoid_rulev2"].astype(int)
H = z["horizons_s"][HK]; NH = len(H); ALPHA = 0.10
D_MAX = 20.0   # zero-shot HST breaks down beyond ~20 m from the robot (median 1 s error 1.7 m at 20-30 m, 32 m beyond 30 m; <=0.35 m below 20 m): those people are excluded
INR = d <= D_MAX; print("excluded beyond", D_MAX, "m:", int((~INR).sum()), "of", len(d))
devr = np.array(sorted(np.unique(rec[spl == "dev"]))); CAL = np.isin(rec, devr[0::2]) & INR; TUNE = np.isin(rec, devr[1::2]) & INR; TEST = (spl == "test") & INR
GE = np.array([3, 5, 8]); GN = ["0–3", "3–5", "5–8", "8+"]; grp = np.digitize(d, GE)
edges = np.array([0, 2, 3, 4, 5, 6, 8, 1000]); bn = np.digitize(d, edges) - 1; BNAMES = [f"{edges[i]:g}–{edges[i+1]:g}" for i in range(6)] + ["8\u201320"]
print("windows CAL", CAL.sum(), "TUNE", TUNE.sum(), "TEST", TEST.sum(), "| test recordings", len(np.unique(rec[TEST])))
def cq(e):
    n = len(e); k = int(np.ceil((n + 1) * (1 - ALPHA)))
    if k > n: raise ValueError(f"conformal rank {k} > n={n}")
    return float(np.sort(e)[k - 1])
QF = np.array([cq(err[CAL, h]) for h in range(NH)])
QG = np.array([[cq(err[CAL & (grp == g), h]) for g in range(4)] for h in range(NH)])
print("fixed radius per horizon", QF.round(3)); print("fixed radius per (horizon, distance group)\n", QG.round(3), "CAL n per group", [int((CAL & (grp == g)).sum()) for g in range(4)])
def replay(mask, h, gamma, by_dist):
    """Returns issued radius for every window in mask (NaN elsewhere)."""
    q_iss = np.full(len(err), np.nan)
    for r in np.unique(rec[mask]):
        ix = np.where(mask & (rec == r))[0]; state = QG[h].copy() if by_dist else np.array([QF[h]] * 4)
        ev = [(tiss[i], 1, i) for i in ix] + [(tiss[i] + int(H[h] * 1e9), 0, i) for i in ix]   # 0 = feedback first at equal times
        for t, kind, i in sorted(ev):
            g = grp[i] if by_dist else 0
            if kind == 1: q_iss[i] = state[g]
            else:
                miss = float(err[i, h] > q_iss[i]); state[g] = max(0.0, state[g] + gamma * (miss - ALPHA))
    return q_iss
GRID = [0.001, 0.003, 0.01, 0.03, 0.1]; GAM = {}
for by in (False, True):
    for h in range(NH):
        best = None
        for gm in GRID:
            q = replay(TUNE, h, gm, by); c = (err[TUNE, h] <= q[TUNE]).mean(); key = (round(abs(c - 0.9), 3), float(np.nanmean(q[TUNE])))
            if best is None or key < best[0]: best = (key, gm, c)
        GAM[(by, h)] = best[1]; print("gamma", "by-dist" if by else "pooled", H[h], "s ->", best[1], "TUNE coverage", round(best[2], 3))
RAD = {}
for h in range(NH):
    RAD[("fixed", h)] = np.full(len(err), QF[h]); RAD[("fixed-by-dist", h)] = QG[h][grp]
    RAD[("ACI", h)] = replay(TEST, h, GAM[(False, h)], False); RAD[("ACI-by-dist", h)] = replay(TEST, h, GAM[(True, h)], True)
METH = ["fixed", "fixed-by-dist", "ACI", "ACI-by-dist"]; MSTY = {"fixed": ("#444", ":", "s"), "fixed-by-dist": ("#8c564b", "--", "D"), "ACI": ("#9467bd", "-.", "^"), "ACI-by-dist": ("#2ca02c", "-", "o")}
tr = np.array(sorted(np.unique(rec[TEST]))); rng = np.random.default_rng(0); BOOT = [rng.choice(tr, len(tr)) for _ in range(300)]
RIDX = {r: np.where(TEST & (rec == r))[0] for r in tr}
def boot(stat, sel):
    vals = []
    for bs in BOOT:
        ii = np.concatenate([RIDX[r] for r in bs]); ii = ii[sel[ii]]
        if len(ii): vals.append(stat(ii))
    return np.percentile(vals, [2.5, 97.5]) if vals else (np.nan, np.nan)
rows = []; MINN = 20
for h in range(NH):
    for i in range(7):
        for lab, lm in (("all", np.ones(len(err), bool)), ("avoid", y == 1), ("not avoid", y == 0)):
            sel = TEST & (bn == i) & lm; n = int(sel.sum())
            row = dict(horizon_s=H[h], bin=BNAMES[i], group=lab, n=n, tracks=int(len(set(zip(rec[sel], z["track"][sel])))), recordings=int(len(np.unique(rec[sel]))))
            if n >= MINN:
                row["err_median"] = float(np.median(err[sel, h])); row["err_q90"] = float(np.quantile(err[sel, h], 0.9))
                lo, hi = boot(lambda ii: np.median(err[ii, h]), TEST & (bn == i) & lm); row["err_lo"], row["err_hi"] = float(lo), float(hi)
                for m in METH:
                    q = RAD[(m, h)]; row[f"rad_{m}"] = float(np.median(q[sel])); row[f"cov_{m}"] = float((err[sel, h] <= q[sel]).mean())
                    lo, hi = boot(lambda ii: (err[ii, h] <= q[ii]).mean(), TEST & (bn == i) & lm); row[f"cov_{m}_lo"], row[f"cov_{m}_hi"] = float(lo), float(hi)
            rows.append(row)
T = pd.DataFrame(rows); T.to_csv(R0 / f"traj_aci_by_distance{TAG}.csv", index=False)
summ = {"windows": {"CAL": int(CAL.sum()), "TUNE": int(TUNE.sum()), "TEST": int(TEST.sum())}, "fixed_radius": QF.tolist(), "fixed_radius_by_group": QG.tolist(), "groups_m": GN, "d_max_m": D_MAX, "excluded_beyond_d_max": int((~INR).sum()),
        "gamma": {f"{'by-dist' if k[0] else 'pooled'}_{H[k[1]]:g}s": v for k, v in GAM.items()},
        "test_coverage": {f"{m}_{H[h]:g}s": float((err[TEST, h] <= RAD[(m, h)][TEST]).mean()) for m in METH for h in range(NH)},
        "test_median_radius": {f"{m}_{H[h]:g}s": float(np.median(RAD[(m, h)][TEST])) for m in METH for h in range(NH)}}
json.dump(summ, open(R0 / f"traj_aci_summary{TAG}.json", "w"), indent=1); print(json.dumps(summ["test_coverage"], indent=0))

# ---------- figure ----------
x = np.arange(7); fig, ax = plt.subplots(4, NH, figsize=(15, 13), sharex=True, gridspec_kw={"height_ratios": [2.2, 2.2, 2.2, 1]})
for h in range(NH):
    th = T[T.horizon_s == H[h]]; a = th[th.group == "all"].set_index("bin").reindex(BNAMES)
    for m in METH:
        c, ls, mk = MSTY[m]; ax[0, h].plot(x, a[f"rad_{m}"], color=c, ls=ls, marker=mk, label=m)
    for lab, c, off in (("avoid", "#d62728", 0.08), ("not avoid", "#1f77b4", -0.08)):
        b = th[th.group == lab].set_index("bin").reindex(BNAMES)
        ax[1, h].errorbar(x + off, b.err_median, yerr=[b.err_median - b.err_lo, b.err_hi - b.err_median], color=c, marker="o", capsize=2, label=f"{lab}: median error")
        ax[1, h].plot(x + off, b.err_q90, color=c, ls=":", marker="_", ms=10, label=f"{lab}: 90th pct error")
    for m in METH:
        c, ls, mk = MSTY[m]; ax[2, h].errorbar(x, a[f"cov_{m}"] * 100, yerr=[(a[f"cov_{m}"] - a[f"cov_{m}_lo"]) * 100, (a[f"cov_{m}_hi"] - a[f"cov_{m}"]) * 100], color=c, ls=ls, marker=mk, capsize=2, label=m)
    ax[2, h].axhline(90, color="k", lw=1); ax[2, h].text(6.4, 90.5, "90% target", fontsize=7, ha="right")
    n_all = a.n.values; n_av = th[th.group == "avoid"].set_index("bin").reindex(BNAMES).n.values
    ax[3, h].bar(x, n_all, color="#ccc"); ax[3, h].bar(x, n_av, color="#d62728")
    for i in range(7): ax[3, h].text(i, n_all[i], f"{n_av[i]}/{n_all[i]}\n{a.tracks.values[i]} trk", ha="center", va="bottom", fontsize=6.5)
    ax[3, h].set_ylim(0, max(n_all) * 1.35)
    ax[0, h].set_title(f"horizon {H[h]:g} s", fontsize=11)
    for r in range(3): ax[r, h].grid(alpha=.3)
    ax[3, h].set_xticks(x); ax[3, h].set_xticklabels(BNAMES); ax[3, h].set_xlabel("Human–robot distance at forecast time (m)")
ax[0, 0].set_ylabel("90%-target uncertainty radius (m)\n(median issued)"); ax[1, 0].set_ylabel("observed position error (m)\nmedian [95% CI] and 90th pct")
ax[2, 0].set_ylabel("empirical coverage (%)\n[95% CI, recording bootstrap]"); ax[3, 0].set_ylabel("test forecasts\n(red = avoid)")
ax[0, 0].legend(fontsize=8); ax[1, 0].legend(fontsize=7); ax[2, 0].legend(fontsize=8, loc="lower left")
fig.suptitle(f"Calibrated uncertainty radius around the zero-shot HST forecast (most likely mode), SCAND LiDAR tracks\nTEST: {int(TEST.sum()):,} forecasts, {len(tr)} recordings; radii calibrated on {int(CAL.sum()):,} dev forecasts; avoid = rule-v2 heuristic\nbins with < {MINN} forecasts left empty; people beyond {D_MAX:g} m excluded (zero-shot HST fails there)", fontsize=11)
plt.tight_layout(); plt.savefig(R0 / f"traj_aci_by_distance{TAG}.png", dpi=130); plt.savefig(R0 / f"traj_aci_by_distance{TAG}.pdf")
print("saved figure")
