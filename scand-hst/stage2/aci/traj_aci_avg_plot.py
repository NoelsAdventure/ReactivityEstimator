"""Same layout as traj_aci_by_distance.png (radius of the 4 methods / error avoid vs not / coverage / counts) but one column: every quantity averaged
over the forecast horizons. STARS: 1 and 2 s; SCAND: 1, 2, 4 s. Reads reports/traj_aci_by_distance{TAG}.csv.
Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; python stage2/aci/traj_aci_avg_plot.py"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R0 = _SELF.parents[3] / "reports"; BN = ["0–2", "2–3", "3–4", "4–5", "5–6", "6–8", "8–20"]
METH = ["fixed", "fixed-by-dist", "ACI", "ACI-by-dist"]; MSTY = {"fixed": ("#444", ":", "s"), "fixed-by-dist": ("#8c564b", "--", "D"), "ACI": ("#9467bd", "-.", "^"), "ACI-by-dist": ("#2ca02c", "-", "o")}
for tag, data in (("_stars", "STARS tracks"), ("", "SCAND LiDAR tracks")):
    T = pd.read_csv(R0 / f"traj_aci_by_distance{tag}.csv"); Hs = sorted(T.horizon_s.unique()); hl = ", ".join(f"{h:.3g}" for h in Hs); x = np.arange(7)
    def avg(group, col):
        M = np.array([T[(T.horizon_s == h) & (T.group == group)].set_index("bin").reindex(BN)[col].values for h in Hs], float)
        return np.where(np.isnan(M).any(0), np.nan, M.mean(0))
    fig, ax = plt.subplots(4, 1, figsize=(8.5, 12), sharex=True, gridspec_kw={"height_ratios": [2.2, 2.2, 2.2, 1]})
    for m in METH:
        c, ls, mk = MSTY[m]; ax[0].plot(x, avg("all", f"rad_{m}"), color=c, ls=ls, marker=mk, label=m); ax[2].plot(x, avg("all", f"cov_{m}") * 100, color=c, ls=ls, marker=mk, label=m)
    for g, c, off in (("avoid", "#d62728", 0.06), ("not avoid", "#1f77b4", -0.06)):
        ax[1].plot(x + off, avg(g, "err_median"), color=c, marker="o", label=f"{g}: median error"); ax[1].plot(x + off, avg(g, "err_q90"), color=c, ls=":", marker="_", ms=10, label=f"{g}: 90th pct error")
    ax[2].axhline(90, color="k", lw=1); ax[2].text(6.4, 90.3, "90% target", fontsize=7, ha="right")
    a = T[(T.horizon_s == Hs[0]) & (T.group == "all")].set_index("bin").reindex(BN); av = T[(T.horizon_s == Hs[0]) & (T.group == "avoid")].set_index("bin").reindex(BN)
    ax[3].bar(x, a.n, color="#ccc"); ax[3].bar(x, av.n, color="#d62728")
    for i in range(7): ax[3].text(i, a.n.values[i], f"{int(av.n.values[i])}/{int(a.n.values[i])}", ha="center", va="bottom", fontsize=7)
    ax[3].set_ylim(0, a.n.max() * 1.3)
    ax[0].set_ylabel("90%-target uncertainty radius (m)\nmedian issued, mean over horizons"); ax[1].set_ylabel("observed position error (m)\nmean over horizons"); ax[2].set_ylabel("empirical coverage (%)\nmean over horizons"); ax[3].set_ylabel("test forecasts\n(red = avoid)")
    for r in range(3): ax[r].grid(alpha=.3)
    ax[0].legend(fontsize=8); ax[1].legend(fontsize=7); ax[2].legend(fontsize=8, loc="lower left")
    ax[3].set_xticks(x); ax[3].set_xticklabels(BN); ax[3].set_xlabel("Human–robot distance at forecast time (m)")
    ax[0].set_title(f"Calibrated uncertainty radius around the zero-shot HST forecast (most likely mode) — {data}\naveraged over horizons {hl} s; TEST {int(a.n.sum()):,} forecasts; avoid = rule-v2 heuristic\nbins with < 20 forecasts empty; people beyond 20 m excluded", fontsize=10)
    plt.tight_layout(); plt.savefig(R0 / f"traj_aci_avg{tag}.png", dpi=130); plt.savefig(R0 / f"traj_aci_avg{tag}.pdf"); plt.close()
    print(tag or "_scand", {m: np.round(avg("all", f"rad_{m}"), 2).tolist() for m in METH}, "| cov", {m: round(float(np.nanmean(avg("all", f"cov_{m}"))) * 100, 1) for m in METH})
