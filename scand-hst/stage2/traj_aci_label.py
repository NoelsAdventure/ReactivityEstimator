"""Trajectory ACI split by avoid / not-avoid (SCAND LiDAR tracks, HST most likely mode). Same data, splits, 20 m cut and update rule as traj_aci.py.
The avoid label (rule-v2 in seconds) is computed only from the observed 1.8 s, so it is known when the forecast is issued and can choose the ACI state causally.
Methods (90% target, per horizon 1/2/4 s; reset per recording; delayed feedback; gamma tuned on TUNE recordings):
  ACI pooled    one state for everyone (started from the CAL 90% radius of everyone)
  ACI by label  one state per label (started from the CAL 90% radius of that label's errors)
Env: ACI_IN=<forecast npz> (default SCAND LiDAR v1_mt/traj_aci_forecasts.npz; STARS: v1_stage2/traj_aci_stars_forecasts.npz), ACI_TAG=<output suffix>, ACI_DATA=<name for the title>.
Forecasts whose target falls after the end of the track (NaN error) are not issued for that horizon.
Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; python stage2/traj_aci_label.py"""
import os
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
DS = (Path(__file__).resolve().parents[2] / "datasets/scand_stars_aligned/v1_mt"); R0 = Path(__file__).resolve().parent.parent / "reports"
IN = Path(os.environ.get("ACI_IN", DS / "traj_aci_forecasts.npz")); TAG = os.environ.get("ACI_TAG", ""); DATA = os.environ.get("ACI_DATA", "SCAND LiDAR tracks"); ONLY_POOLED = os.environ.get("ACI_POOLED_ONLY", "0") == "1"; LABNOTE = os.environ.get("ACI_LABNOTE", "rule-v2 heuristic from the observed 1.8 s")
z = np.load(IN); rec, spl, tiss, err, d, y, trk = z["rec"], z["split"], z["t_issue_ns"], z["err"], z["dist"], z["avoid_rulev2"].astype(int), z["track"]
H = z["horizons_s"]; NH = len(H); V = np.isfinite(err); HL = [f"{h:.3g}" for h in H]; ALPHA = 0.10; D_MAX = 20.0; INR = d <= D_MAX
devr = np.array(sorted(np.unique(rec[spl == "dev"]))); CAL = np.isin(rec, devr[0::2]) & INR; TUNE = np.isin(rec, devr[1::2]) & INR; TEST = (spl == "test") & INR
edges = np.array([0, 2, 3, 4, 5, 6, 8, 1000]); bn = np.digitize(d, edges) - 1; BN = [f"{edges[i]:g}–{edges[i+1]:g}" for i in range(6)] + ["8–20"]
def cq(e):
    n = len(e); k = int(np.ceil((n + 1) * (1 - ALPHA)))
    if k > n: raise ValueError(f"rank {k} > n={n}")
    return float(np.sort(e)[k - 1])
Q0 = {("pooled", h): np.array([cq(err[CAL & V[:, h], h])] * 2) for h in range(NH)}
Q0.update({("label", h): np.array([cq(err[CAL & V[:, h] & (y == c), h]) for c in (0, 1)]) for h in range(NH)})
print("CAL n avoid", int((CAL & (y == 1)).sum()), "not", int((CAL & (y == 0)).sum()))
for h in range(NH): print(HL[h], "s initial radius pooled", Q0[("pooled", h)][0].round(3), "| by label not/avoid", Q0[("label", h)].round(3))
def replay(mask, h, gamma, kind):
    q_iss = np.full(len(err), np.nan); mask = mask & V[:, h]
    for r in np.unique(rec[mask]):
        ix = np.where(mask & (rec == r))[0]; st = Q0[(kind, h)].copy()
        ev = sorted([(tiss[i], 1, i) for i in ix] + [(tiss[i] + int(H[h] * 1e9), 0, i) for i in ix])
        for t, k, i in ev:
            g = y[i] if kind == "label" else 0
            if k == 1: q_iss[i] = st[g]
            else: st[g] = max(0.0, st[g] + gamma * (float(err[i, h] > q_iss[i]) - ALPHA))
    return q_iss
GRID = [0.001, 0.003, 0.01, 0.03, 0.1]; GAM = {}; RAD = {}
for kind in ("pooled", "label"):
    for h in range(NH):
        best = None
        for gm in GRID:
            q = replay(TUNE, h, gm, kind); TU = TUNE & V[:, h]
            cs = [(err[TU & (y == c), h] <= q[TU & (y == c)]).mean() for c in (0, 1)] if kind == "label" else [(err[TU, h] <= q[TU]).mean()]
            key = (round(max(abs(c - 0.9) for c in cs), 3), float(np.nanmean(q[TU])))
            if best is None or key < best[0]: best = (key, gm)
        GAM[(kind, h)] = best[1]; RAD[(kind, h)] = replay(TEST, h, best[1], kind)
        print(kind, H[h], "s gamma", best[1])
tr = np.array(sorted(np.unique(rec[TEST]))); rng = np.random.default_rng(0); BOOT = [rng.choice(tr, len(tr)) for _ in range(300)]; RIDX = {r: np.where(TEST & (rec == r))[0] for r in tr}
def boot(stat, sel):
    v = []
    for bs in BOOT:
        ii = np.concatenate([RIDX[r] for r in bs]); ii = ii[sel[ii]]
        if len(ii): v.append(stat(ii))
    return np.percentile(v, [2.5, 97.5]) if v else (np.nan, np.nan)
rows = []; MINN = 20
for h in range(NH):
    for c, lab in ((1, "avoid"), (0, "not avoid")):
        for i in list(range(7)) + [-1]:
            sel = TEST & V[:, h] & (y == c) & ((bn == i) if i >= 0 else True); n = int(sel.sum())
            row = dict(horizon_s=H[h], label=lab, bin=BN[i] if i >= 0 else "all", n=n, tracks=int(len(set(zip(rec[sel], trk[sel])))))
            if n >= MINN:
                row["err_median"] = float(np.median(err[sel, h])); row["err_q90"] = float(np.quantile(err[sel, h], 0.9))
                for kind in ("pooled", "label"):
                    q = RAD[(kind, h)]; row[f"rad_{kind}"] = float(np.median(q[sel])); row[f"cov_{kind}"] = float((err[sel, h] <= q[sel]).mean())
                    lo, hi = boot(lambda ii: (err[ii, h] <= q[ii]).mean(), sel.copy()); row[f"cov_{kind}_lo"], row[f"cov_{kind}_hi"] = float(lo), float(hi)
            rows.append(row)
T = pd.DataFrame(rows); T.to_csv(R0 / f"traj_aci_label{TAG}.csv", index=False)
print(T[T.bin == "all"][["horizon_s", "label", "n", "err_median", "rad_pooled", "cov_pooled", "rad_label", "cov_label"]].round(3).to_string(index=False))
json.dump({"gamma": {f"{k[0]}_{HL[k[1]]}s": v for k, v in GAM.items()}, "initial_radius": {f"{k[0]}_{HL[k[1]]}s": v.tolist() for k, v in Q0.items()}}, open(R0 / f"traj_aci_label{TAG}.json", "w"), indent=1)
x = np.arange(7); fig, ax = plt.subplots(4, NH, figsize=(15, 12.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 2.2, 2.2, 1]})
C = {"avoid": "#d62728", "not avoid": "#1f77b4"}
for h in range(NH):
    th = T[(T.horizon_s == H[h]) & (T.bin != "all")]
    for lab, off in (("avoid", 0.07), ("not avoid", -0.07)):
        b = th[th.label == lab].set_index("bin").reindex(BN); c = C[lab]
        if not ONLY_POOLED: ax[0, h].plot(x + off, b.rad_label, color=c, marker="o", label=f"{lab}: ACI by label")
        ax[0, h].plot(x + off, b.rad_pooled, color=c, marker="o" if ONLY_POOLED else "^", ls="-" if ONLY_POOLED else "--", alpha=1 if ONLY_POOLED else 0.6, label=f"{lab}" if ONLY_POOLED else f"{lab}: ACI pooled")
        ax[1, h].plot(x + off, b.err_median, color=c, marker="o", label=f"{lab}: median error")
        ax[1, h].plot(x + off, b.err_q90, color=c, marker="_", ms=10, ls=":", label=f"{lab}: 90th pct error")
        for kind, mk, ls, al in ((("pooled", "o", "-", 1.0),) if ONLY_POOLED else (("label", "o", "-", 1.0), ("pooled", "^", "--", 0.6))):
            ax[2, h].errorbar(x + off, b[f"cov_{kind}"] * 100, yerr=[(b[f"cov_{kind}"] - b[f"cov_{kind}_lo"]) * 100, (b[f"cov_{kind}_hi"] - b[f"cov_{kind}"]) * 100], color=c, marker=mk, ls=ls, alpha=al, capsize=2, label=lab if ONLY_POOLED else f"{lab}: ACI {'by label' if kind == 'label' else 'pooled'}")
    ax[2, h].axhline(90, color="k", lw=1); ax[2, h].text(6.4, 90.4, "90% target", fontsize=7, ha="right")
    a_ = th[th.label == "avoid"].set_index("bin").reindex(BN); n_ = th[th.label == "not avoid"].set_index("bin").reindex(BN)
    ax[3, h].bar(x, a_.n + n_.n, color="#ccc"); ax[3, h].bar(x, a_.n, color="#d62728")
    for i in range(7): ax[3, h].text(i, a_.n.values[i] + n_.n.values[i], f"{a_.n.values[i]}/{a_.n.values[i] + n_.n.values[i]}", ha="center", va="bottom", fontsize=7)
    ax[3, h].set_ylim(0, (a_.n + n_.n).max() * 1.3)
    ax[0, h].set_title(f"horizon {HL[h]} s  (scored test forecasts: {int((TEST & V[:, h]).sum()):,})", fontsize=10.5)
    for r in range(3): ax[r, h].grid(alpha=.3)
    ax[3, h].set_xticks(x); ax[3, h].set_xticklabels(BN); ax[3, h].set_xlabel("Human–robot distance at forecast time (m)")
ax[0, 0].set_ylabel("forecast uncertainty radius (m)\n90% target, median issued"); ax[1, 0].set_ylabel("observed position error (m)"); ax[2, 0].set_ylabel("empirical coverage (%)\n[95% CI, recording bootstrap]"); ax[3, 0].set_ylabel("test forecasts\n(red = avoid)")
ax[0, 0].legend(fontsize=7); ax[1, 0].legend(fontsize=7); ax[2, 0].legend(fontsize=7, loc="lower left")
HEAD = "Forecaster error radius (ACI, one radius for everyone) around the zero-shot HST forecast (most likely mode)" if ONLY_POOLED else "ACI uncertainty radius around the zero-shot HST forecast (most likely mode), split by avoid / not avoid"
LABL = f"results shown separately for avoid = {LABNOTE}" if ONLY_POOLED else f"avoid = {LABNOTE} (known at forecast time)"
fig.suptitle(f"{HEAD} — {DATA}\nTEST {int(TEST.sum()):,} forecasts ({int((TEST & (y == 1)).sum())} avoid), {len(tr)} recordings; {LABL}\nbins with < {MINN} forecasts left empty; people beyond {D_MAX:g} m excluded", fontsize=11)
plt.tight_layout(); SF = "_pooled" if ONLY_POOLED else ""; plt.savefig(R0 / f"traj_aci_label{TAG}{SF}.png", dpi=130); plt.savefig(R0 / f"traj_aci_label{TAG}{SF}.pdf"); print("saved")
