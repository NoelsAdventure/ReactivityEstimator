"""Step 4: figures. One per clip (a row per person, avoid people first): P(avoid) of the estimator (mean of 3 encoder seeds x 3 probes, band = min/max-ish +-1 std) against time since the person was first seen, the labelled clip shaded,
the annotator vote share for 'avoid' solid inside the clip and faint hatched outside (ASSUMED hold, not labelled), plus distance to the robot. Summary figure + per-person table. Output reports/timeline/*.png, timeline_people.csv. Usage: python stage2/timeline_plot.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
from common import WS

D = WS / "datasets/scand_stars_aligned/v1_stage2"; W = D / "stage2a/timeline_filled"; R = WS / "scand-hst/reports/timeline"; R.mkdir(exist_ok=True, parents=True)
AV, NA, INK, GR = "#d55e00", "#0072b2", "#222222", "#888888"
s = pd.read_csv(W / "scores.csv"); pp = pd.read_csv(D / "timeline/people.csv"); z = np.load(W / "sns_test_v1.npz")
s = s.merge(pp[["clip", "person", "clip_t0", "clip_t1", "src", "person_action_label", "pa0", "min", "max"]], on=["clip", "person"])
pos = z["pos"]; rob = z["robot"]; s["dist"] = [float(np.hypot(*(pos[e, k, -1, :2] - rob[e, -1, :2]))) for e, k in zip(s.episode, s.slot)]
s["t"] = (s.t_end_ns - s["min"]) / 1e9; s["tc0"] = (s.clip_t0 - s["min"]) / 1e9; s["tc1"] = (s.clip_t1 - s["min"]) / 1e9; s["avoid"] = s.person_action_label == 0; s["rel"] = (s.t_end_ns - s.clip_t0) / 1e9
seen = pp.set_index(["clip", "person"])

def fig_clip(clip, g):
    people = sorted(g.groupby("person"), key=lambda kv: (not kv[1].avoid.iloc[0], -kv[1].pa0.iloc[0])); n = len(people)
    fig, axs = plt.subplots(2 * n, 1, figsize=(8.5, 2.5 * n), gridspec_kw=dict(height_ratios=[3, 1] * n), sharex=False, squeeze=False); axs = axs[:, 0]
    for i, (p, d) in enumerate(people):
        d = d.sort_values("t"); a, b = axs[2 * i], axs[2 * i + 1]; c = AV if d.avoid.iloc[0] else NA; t0, t1 = d.tc0.iloc[0], d.tc1.iloc[0]; lo, hi = d.t.min() - 0.3, d.t.max() + 0.3; lo = min(lo, t0 - 0.3); hi = max(hi, t1 + 0.3)
        for ax in (a, b): ax.axvspan(t0, t1, color="#999999", alpha=0.15, lw=0); ax.set_xlim(lo, hi)
        v = d.pa0.iloc[0]
        a.hlines(v, lo, t0, color=c, lw=1.2, alpha=0.3, ls=(0, (2, 2))); a.hlines(v, t1, hi, color=c, lw=1.2, alpha=0.3, ls=(0, (2, 2))); a.fill_between([lo, t0], 0, v, color=c, alpha=0.06, hatch="//", lw=0); a.fill_between([t1, hi], 0, v, color=c, alpha=0.06, hatch="//", lw=0)
        a.hlines(v, t0, t1, color=INK, lw=2.6)
        a.plot(d.t, d.p_avoid, color=c, lw=1.6); a.fill_between(d.t, (d.p_avoid - d.p_std).clip(0, 1), (d.p_avoid + d.p_std).clip(0, 1), color=c, alpha=0.2, lw=0)
        part = d[d.n_obs < 10]; a.plot(part.t, part.p_avoid, "o", ms=2.5, mfc="white", mec=c, lw=0)
        a.set_ylim(-0.03, 1.03); a.set_ylabel("P(avoid)", fontsize=8); a.tick_params(labelsize=7, labelbottom=False); a.spines[["top", "right"]].set_visible(False)
        kind = "AVOID" if d.avoid.iloc[0] else "not avoid"; src = "camera track" if d.src.iloc[0] == "hmr2" else "survey positions only (10 steps)"
        a.set_title(f"person {p} | human label: {kind} (avoid vote share {v:.2f}) | {src}", fontsize=8.5, loc="left", color=INK)
        b.plot(d.t, d.dist, color=GR, lw=1.2); b.set_ylabel("m to robot", fontsize=7); b.tick_params(labelsize=7, labelbottom=(i == n - 1)); b.spines[["top", "right"]].set_visible(False); b.set_ylim(0, max(6, d.dist.max() * 1.1))
        if i == 0: a.text(t0, 0.97, " labelled clip", fontsize=7, color=GR, va="top")
        if t0 - lo > 1.5: a.text(lo + 0.05, 0.97, "hatched = label ASSUMED", fontsize=7, color=GR, va="top")
    axs[-1].set_xlabel("seconds since this person was first seen", fontsize=8); fig.suptitle(f"clip {clip}: estimator P(avoid) vs human label  (black = annotator vote share in the clip; open dots = window with gaps)", fontsize=9, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.985)); fig.savefig(R / f"{clip}.png", dpi=110); plt.close(fig)

for clip, g in s.groupby("clip"): fig_clip(clip, g)
# summary
fig, ax = plt.subplots(figsize=(7.5, 3.8)); bins = np.arange(-6, 9.01, 0.5); rng = np.random.default_rng(0)
for lab, c, nm in ((True, AV, "human-labelled avoid"), (False, NA, "not avoid")):
    g = s[s.avoid == lab]; xs, m, lo_, hi_ = [], [], [], []
    for b0 in bins[:-1]:
        d = g[(g.rel >= b0) & (g.rel < b0 + 0.5)]; per = d.groupby(["clip", "person"]).p_avoid.mean()
        if len(per) < 5: continue
        bs = [rng.choice(per.values, len(per)).mean() for _ in range(300)]; xs.append(b0 + 0.25); m.append(per.mean()); lo_.append(np.percentile(bs, 5)); hi_.append(np.percentile(bs, 95))
    ax.plot(xs, m, color=c, lw=2, label=f"{nm} ({g.groupby(['clip','person']).ngroups} people)"); ax.fill_between(xs, lo_, hi_, color=c, alpha=0.2, lw=0)
dur = (s.clip_t1 - s.clip_t0).median() / 1e9; ax.axvspan(0, dur, color="#999999", alpha=0.15, lw=0); ax.text(dur / 2, 0.02, "labelled clip", ha="center", fontsize=8, color=GR)
ax.set_xlabel("seconds since the labelled clip started (negative = before)"); ax.set_ylabel("mean P(avoid)"); ax.set_ylim(0, 1); ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
ax.set_title("Estimator output around the labelled clip (bins with >= 5 people, 90% bootstrap band)", fontsize=9, loc="left"); fig.tight_layout(); fig.savefig(R / "summary.png", dpi=120)
rows = []
for (clip, p), d in s.groupby(["clip", "person"]):
    ins = d[(d.t_end_ns >= d.clip_t0.iloc[0]) & (d.t_end_ns <= d.clip_t1.iloc[0] + 0.3e9)]; out = d.drop(ins.index)
    rows.append(dict(clip=clip, person=p, human_avoid=bool(d.avoid.iloc[0]), vote_avoid=d.pa0.iloc[0], src=d.src.iloc[0], seen_s=d.t.max() - d.t.min(), in_clip=ins.p_avoid.mean(), outside=out.p_avoid.mean() if len(out) else np.nan, n_in=len(ins), n_out=len(out)))
t = pd.DataFrame(rows); t.to_csv(R / "timeline_people.csv", index=False); print(len(t), "people plotted;", s["clip"].nunique(), "clips"); print(t.groupby("human_avoid")[["seen_s", "in_clip", "outside"]].median().round(2)); print("people with windows outside the clip:", int(t.n_out.gt(0).sum()), "| outside mean by group:\n", t.groupby("human_avoid").outside.mean().round(3))
