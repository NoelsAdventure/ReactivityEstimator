"""Per-person P(avoid) vs distance on the 399 survey people, for P3 (heuristic-trained probe) and survey-label LR, STARS and Hybrid.
Colour = human label; filled = predicted avoid (fold threshold from training recordings), hollow = predicted not avoid. Out-of-fold scores (p2r_improve machinery).
Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; SNS_DIR=sns_native_all_filled PYTHONPATH=src:stage2 python stage2/p2r/scores_distance_survey.py"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
from pathlib import Path
src = (_SELF.parents[1] / "p2r_improve.py").read_text(); head = src[: src.index("res = {}")]
ns = {"__file__": str(_SELF.parents[1] / "p2r_improve.py")}; exec(compile(head, "p2r_improve_head", "exec"), ns); globals().update({k: v for k, v in ns.items() if k != "__file__"})
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ee, ss = meta.episode.values, meta.slot.values
d = np.linalg.norm(z["pos"][ee, ss, -1, :2] - z["robot"][ee, -1, :2], axis=1)
rng = np.random.default_rng(1); dj = d
fig, ax = plt.subplots(2, 2, figsize=(12, 8.5), sharex=True)
for j, (nm, k) in enumerate((("STARS", "STARS"), ("Hybrid", "hybrid"))):
    for i, (lab, (sc, pr)) in enumerate((("P3: probe trained on heuristic labels", run_fixed(Pn[k])), ("survey-label LR: trained on human labels", run_lr(LAT[k])))):
        a = ax[i, j]
        for cls, c, lbl in ((0, "#1f77b4", "human: not avoid"), (1, "#d62728", "human: avoid")):
            for p_, fill in ((1, True), (0, False)):
                m = (y == cls) & (pr == p_)
                a.scatter(dj[m], sc[m], s=22 if cls else 14, facecolors=c if fill else "none", edgecolors=c, alpha=0.85 if cls else 0.45, lw=0.9,
                          label=f"{lbl}, predicted {'avoid' if p_ else 'not'} ({m.sum()})", zorder=3 if cls else 2)
        for x_ in (2, 3, 4, 5, 6, 8): a.axvline(x_, color="#ddd", lw=0.6, zorder=0)
        far = d >= 3
        a.set_title(f"{nm} — {lab}\nF1 all {f1(y, pr):.2f} | beyond 3 m: caught {int(((pr == 1) & (y == 1) & far).sum())}/{int((y[far] == 1).sum())} avoiders, {int(((pr == 1) & (y == 0) & far).sum())} false alarms", fontsize=9.5)
        a.set_ylabel("P(avoid), out-of-fold"); a.grid(alpha=.25); a.set_xlim(0, 13); a.legend(fontsize=7, loc="upper right")
for a in ax[1]: a.set_xlabel("person–robot distance at last frame of the labelled clip (m)")
fig.suptitle("399 survey people (64 human avoid): filled = predicted avoid at the fold threshold (chosen on training recordings), hollow = predicted not avoid", fontsize=10)
plt.tight_layout(); plt.savefig("reports/scores_vs_distance_survey.png", dpi=130)
