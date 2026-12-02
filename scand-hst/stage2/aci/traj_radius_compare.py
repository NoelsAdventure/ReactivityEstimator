"""Uncertainty radius of avoid vs not-avoid people vs human-robot distance (forecaster error radius, HST most likely mode).
Each group gets its own 90%-target radius from ACI on forecast errors (state per horizon and group; traj_aci_label.py 'by label' columns),
so the radius shows how far that group's real positions fall from the forecast. Reads reports/traj_aci_label{TAG}.csv.
Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; python stage2/aci/traj_radius_compare.py   (makes SCAND and STARS figures)"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R0 = _SELF.parents[3] / "reports"
BN = ["0–2", "2–3", "3–4", "4–5", "5–6", "6–8", "8–20"]; C = {"avoid": "#d62728", "not avoid": "#1f77b4"}
for tag, data in (("", "SCAND LiDAR tracks (18 test recordings)"), ("_stars", "STARS tracks (12 test recordings)")):
    T = pd.read_csv(R0 / f"traj_aci_label{tag}.csv"); Hs = sorted(T.horizon_s.unique()); x = np.arange(7)
    fig, ax = plt.subplots(3, len(Hs), figsize=(14, 9), sharex=True, gridspec_kw={"height_ratios": [3, 1.6, 1]})
    for j, h in enumerate(Hs):
        th = T[(T.horizon_s == h) & (T.bin != "all")]
        for lab, off in (("avoid", 0.06), ("not avoid", -0.06)):
            b = th[th.label == lab].set_index("bin").reindex(BN); allr = T[(T.horizon_s == h) & (T.bin == "all") & (T.label == lab)].iloc[0]
            ax[0, j].plot(x + off, b.rad_label, color=C[lab], marker="o", lw=2, label=f"{lab} (all distances: {allr.rad_label:.2f} m)")
            ax[1, j].errorbar(x + off, b.cov_label * 100, yerr=[(b.cov_label - b.cov_label_lo) * 100, (b.cov_label_hi - b.cov_label) * 100], color=C[lab], marker="o", capsize=2, label=lab)
        ax[1, j].axhline(90, color="k", lw=1)
        a_ = th[th.label == "avoid"].set_index("bin").reindex(BN).n.values; n_ = th[th.label == "not avoid"].set_index("bin").reindex(BN).n.values
        ax[2, j].bar(x, a_ + n_, color="#ccc"); ax[2, j].bar(x, a_, color="#d62728")
        for i in range(7): ax[2, j].text(i, a_[i] + n_[i], f"{a_[i]}/{a_[i] + n_[i]}", ha="center", va="bottom", fontsize=7)
        ax[2, j].set_ylim(0, (a_ + n_).max() * 1.3); ax[0, j].set_title(f"forecast horizon {h:.3g} s", fontsize=11); ax[0, j].legend(fontsize=8)
        for r in range(2): ax[r, j].grid(alpha=.3)
        ax[2, j].set_xticks(x); ax[2, j].set_xticklabels(BN); ax[2, j].set_xlabel("Human–robot distance at forecast time (m)")
    ax[0, 0].set_ylabel("forecast uncertainty radius (m)\n90% target, median issued"); ax[1, 0].set_ylabel("coverage check (%)\n[95% CI]"); ax[2, 0].set_ylabel("test forecasts\n(red = avoid)")
    fig.suptitle(f"Forecaster error radius: avoid vs not avoid vs human–robot distance — zero-shot HST (most likely mode), {data}\neach group has its own 90% radius from ACI on its forecast errors; avoid = rule-v2 heuristic from the observed history; bins with < 20 forecasts empty; people beyond 20 m excluded", fontsize=10.5)
    plt.tight_layout(); plt.savefig(R0 / f"traj_radius_compare{tag}.png", dpi=130); plt.savefig(R0 / f"traj_radius_compare{tag}.pdf"); plt.close(); print("saved", tag)
