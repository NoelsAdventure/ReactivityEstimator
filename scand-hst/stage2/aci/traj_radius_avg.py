"""STARS averages 1 and 2 s (its 2.67 s horizon is reached by only 41% of people, too few avoiders per bin); SCAND averages 1, 2 and 4 s.
90%-target forecaster uncertainty radius vs human-robot distance, AVERAGED over the forecast horizons, avoid vs not avoid.
Per distance bin and group: mean over horizons of the median issued ACI radius (each group its own radius; traj_aci_label{TAG}.csv 'rad_label').
Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; python stage2/aci/traj_radius_avg.py"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R0 = _SELF.parents[3] / "reports"; BN = ["0–2", "2–3", "3–4", "4–5", "5–6", "6–8", "8–20"]; C = {"avoid": "#d62728", "not avoid": "#1f77b4"}
for tag, data in (("_stars", "STARS tracks"), ("", "SCAND LiDAR tracks")):
    T = pd.read_csv(R0 / f"traj_aci_label{tag}.csv"); Hs = sorted(T.horizon_s.unique()); Hs = [h for h in Hs if h < 2.5] if tag == "_stars" else Hs   # STARS: 2.67 s only reached by 41% of people -> average 1 and 2 s
    hl = ", ".join(f"{h:.3g}" for h in Hs); x = np.arange(7)
    fig, ax = plt.subplots(3, 1, figsize=(8, 7.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.5, 1]}); out = {}
    for lab, off in (("avoid", 0.05), ("not avoid", -0.05)):
        R = np.array([T[(T.horizon_s == h) & (T.label == lab)].set_index("bin").reindex(BN).rad_label.values for h in Hs])
        Cv = np.array([T[(T.horizon_s == h) & (T.label == lab)].set_index("bin").reindex(BN).cov_label.values for h in Hs])
        r = np.nanmean(R, 0) if not np.isnan(R).all() else R[0]; r[np.isnan(R).any(0)] = np.nan
        cv = np.nanmean(Cv, 0); cv[np.isnan(Cv).any(0)] = np.nan
        allr = np.mean([T[(T.horizon_s == h) & (T.label == lab) & (T.bin == "all")].rad_label.iloc[0] for h in Hs])
        ax[0].plot(x + off, r, color=C[lab], marker="o", lw=2, label=f"{lab} (all distances: {allr:.2f} m)"); ax[1].plot(x + off, cv * 100, color=C[lab], marker="o", label=lab)
        out[lab] = r; print(tag or "_scand", lab, np.round(r, 2), "all", round(allr, 2), "cov", np.round(cv * 100, 1))
    ax[1].axhline(90, color="k", lw=1)
    th = T[(T.horizon_s == Hs[0]) & (T.bin != "all")]; a_ = th[th.label == "avoid"].set_index("bin").reindex(BN).n.values; n_ = th[th.label == "not avoid"].set_index("bin").reindex(BN).n.values
    ax[2].bar(x, a_ + n_, color="#ccc"); ax[2].bar(x, a_, color="#d62728")
    for i in range(7): ax[2].text(i, a_[i] + n_[i], f"{a_[i]}/{a_[i] + n_[i]}", ha="center", va="bottom", fontsize=7)
    ax[2].set_ylim(0, (a_ + n_).max() * 1.3)
    ax[0].set_ylabel("90%-target uncertainty radius (m)\nmean over horizons"); ax[1].set_ylabel("coverage (%)\nmean over horizons"); ax[2].set_ylabel(f"test forecasts\n({Hs[0]:.3g} s; red = avoid)")
    ax[0].legend(fontsize=9); ax[0].grid(alpha=.3); ax[1].grid(alpha=.3); ax[2].set_xticks(x); ax[2].set_xticklabels(BN); ax[2].set_xlabel("Human–robot distance at forecast time (m)")
    ax[0].set_title(f"Forecaster uncertainty radius (90% target), avoid vs not avoid — {data}\nzero-shot HST, most likely mode; ACI radius per group, averaged over horizons {hl} s\navoid = rule-v2 heuristic; bins with < 20 forecasts empty; people beyond 20 m excluded", fontsize=10)
    plt.tight_layout(); plt.savefig(R0 / f"traj_radius_avg{tag}.png", dpi=130); plt.savefig(R0 / f"traj_radius_avg{tag}.pdf"); plt.close()
