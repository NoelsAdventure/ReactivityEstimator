"""Survey AUROC by distance with probes trained on the HEURISTIC rule-v2 labels of the STARS people ("check B" / P3), scored on the 399 survey people.
Probe = all399_eval.fit_probe_k (Linear(256 [+12 cues], 2), Adam, 400 epochs; epoch chosen on the STARS dev split), 3 head seeds averaged per encoder seed.
Models: STARS, STARS + visual cues, Hybrid, Hybrid + visual cues (encoder seeds 0-2), STARS + HST forecast (stars_fc_s0) and Hybrid + HST forecast (hybrid_fc_s0), seed 0, original encoders; survey
windows extended with the HST forecast). Cues = cue_feats10 + observed head/body shares (STARS people: cues_released.npz, ~15% have a body cue).
AUROC per distance bin (person-robot at the last frame of the clip); bins without both classes are skipped. Line = mean over encoder seeds, shaded = range;
whiskers on 'all' = clip bootstrap 95% CI of the seed-mean score. Output reports/auroc_distance_p3.{png,json}.
Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; SNS_DIR=sns_native_all_filled PYTHONPATH=src:stage2 python stage2/p2r/auroc_distance_p3.py"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import json
from pathlib import Path
src = (_SELF.parents[1] / "p2r_improve.py").read_text(); head = src[: src.index("res = {}")]
ns = {"__file__": str(_SELF.parents[1] / "p2r_improve.py")}; exec(compile(head, "p2r_improve_head", "exec"), ns); globals().update({k: v for k, v in ns.items() if k != "__file__"})
from sklearn.metrics import roc_auc_score
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
from ours.cues import cue_feats10
import all399_eval as AE
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ee, ss = meta.episode.values, meta.slot.values
cz = np.load(OUT / "sns_native_all_filled/cues.npz"); hh, bb = cz["head"], cz["body"]; hok, bok = np.isfinite(hh), np.isfinite(bb)
F10 = cue_feats10(np.nan_to_num(hh), np.nan_to_num(bb), hok, bok, np.nan_to_num(z["pos"]), z["robot"][:, None])
CUE_S = np.hstack([F10[ee, ss], hok[ee, ss].mean(-1)[:, None], bok[ee, ss].mean(-1)[:, None]]).astype(np.float32)
st = AE.store; spl = AE.sp; c = np.load(OUT.parent / "cues_released.npz")
G = cue_feats10(np.nan_to_num(c["head"]), np.nan_to_num(c["body"]), c["head_ok"], c["body_ok"], np.nan_to_num(st["pos"]), st["robot"][:, None])
def cue_nodes(k):
    r, p, _ = AE.target_nodes(st, spl[k]); return np.hstack([G[r, p], c["head_ok"][r, p].mean(-1)[:, None], c["body_ok"][r, p].mean(-1)[:, None]]).astype(np.float32)
CT = {k: cue_nodes(k) for k in ("train", "dev")}; FC = OUT.parent.parent / "v1_stage2_fc/stage2a"
def p3_scores(lat_dir, run, cue):
    lat = np.load(lat_dir / run / "latents.npz"); hl = np.load(lat_dir / run / "human_latents_sns_native_all_filled.npy"); Xt, Xd, Xh = lat["train"], lat["dev"], hl
    if cue: Xt, Xd, Xh = np.hstack([Xt, CT["train"]]), np.hstack([Xd, CT["dev"]]), np.hstack([Xh, CUE_S])
    S = 0
    for h in range(3):
        lin, _ = AE.fit_probe_k(Xt, AE.Y["person"]["train"], Xd, AE.Y["person"]["dev"], h, 2); S = S + AE.pred_k(lin, Xh)[:, 1] / 3
    return S
MODELS = {"STARS": [(OUT, f"stars_release_m_s{k}", False) for k in range(3)], "STARS + visual cues": [(OUT, f"stars_release_m_s{k}", True) for k in range(3)],
          "Hybrid": [(OUT, f"hybrid_release_m_s{k}", False) for k in range(3)], "Hybrid + visual cues": [(OUT, f"hybrid_release_m_s{k}", True) for k in range(3)],
          "STARS + HST forecast": [(FC, "stars_fc_s0", False)], "Hybrid + HST forecast": [(FC, "hybrid_fc_s0", False)]}
SC = {n: [p3_scores(*a) for a in lst] for n, lst in MODELS.items()}
d = np.linalg.norm(z["pos"][ee, ss, -1, :2] - z["robot"][ee, -1, :2], axis=1); edges = np.array([0, 2, 3, 4, 5, 6, 100]); b = np.digitize(d, edges) - 1; NB = 5
names = [f"{edges[i]:g}–{edges[i+1]:g}" for i in range(NB)]
def au(s, m): return roc_auc_score(y[m], s[m]) if (y[m].sum() > 0 and (1 - y[m]).sum() > 0) else np.nan
res = {}
for n, ss_ in SC.items():
    A = np.array([[au(s, b == i) for i in range(NB)] + [au(s, np.ones(len(y), bool))] for s in ss_]); mean_s = np.mean(ss_, 0)
    bs = [roc_auc_score(y[i], mean_s[i]) for i in BI]; res[n] = {"n_seeds": len(ss_), "auroc_per_seed": A.tolist(), "mean": np.nanmean(A, 0).tolist(), "all_ci_seedmean": np.percentile(bs, [2.5, 97.5]).tolist()}
    print(f"{n:24s} all {np.nanmean(A[:, -1]):.3f}" + (f" (seeds {np.round(A[:, -1], 3).tolist()})" if len(ss_) > 1 else "") + " | bins", np.round(np.nanmean(A[:, :NB], 0), 3))
sty = {"STARS": ("#1f77b4", "-", "o"), "STARS + visual cues": ("#17becf", "-.", "v"), "Hybrid": ("#d62728", "-", "s"), "Hybrid + visual cues": ("#2ca02c", "-.", "^"), "STARS + HST forecast": ("#8c564b", "--", "P"), "Hybrid + HST forecast": ("#ff7f0e", "--", "D")}
npos = [int(((b == i) & (y == 1)).sum()) for i in range(NB)]; nn = [int((b == i).sum()) for i in range(NB)]
fig, ax = plt.subplots(2, 1, figsize=(8.5, 7.5), gridspec_kw={"height_ratios": [3, 1]})
xs = np.arange(NB + 1)
for k_, (n, r) in enumerate(res.items()):
    A = np.array(r["auroc_per_seed"]); mu = np.nanmean(A, 0); off = (k_ - 2.5) * 0.05
    ax[0].plot(xs[:NB] + off, mu[:NB], marker=sty[n][2], color=sty[n][0], ls=sty[n][1], ms=6, label=f"{n}  all {mu[-1]:.3f}" + (f" (seeds {A[:, -1].min():.2f}–{A[:, -1].max():.2f})" if len(A) > 1 else " (seed 0)"))
    if len(A) > 1: ax[0].fill_between(xs[:NB] + off, np.nanmin(A[:, :NB], 0), np.nanmax(A[:, :NB], 0), color=sty[n][0], alpha=0.10, lw=0)
    ci = r["all_ci_seedmean"]; ax[0].errorbar(NB + off, mu[-1], yerr=[[mu[-1] - ci[0]], [ci[1] - mu[-1]]], marker=sty[n][2], color=sty[n][0], capsize=3)
ax[0].axhline(0.5, color="k", ls=":", lw=1); ax[0].text(NB + 0.35, 0.505, "chance", fontsize=8, ha="right")
ax[0].set_xticks(xs); ax[0].set_xticklabels(names + ["all"]); ax[0].set_ylim(0.3, 1.0); ax[0].set_ylabel("AUROC (avoid vs not), survey labels"); ax[0].grid(alpha=.3); ax[0].legend(fontsize=8, loc="lower left")
ax[0].set_title("Survey AUROC by distance, probe trained on the HEURISTIC rule-v2 labels of the STARS people (12k), no survey labels used\n"
                "399 survey people, 64 avoid; encoder seeds 0–2 (line = mean, shaded = range); 'all' whiskers = clip-bootstrap 95% CI\nbins with few avoiders (4–5 m: 6, 5–6 m: 2) are very noisy", fontsize=9)
ax[1].bar(range(NB), nn, color="#ccc"); ax[1].bar(range(NB), npos, color="#d62728")
for i in range(NB): ax[1].text(i, nn[i], f"{npos[i]}/{nn[i]}", ha="center", va="bottom", fontsize=8)
ax[1].set_xticks(range(NB)); ax[1].set_xticklabels(names); ax[1].set_ylim(0, max(nn) * 1.2); ax[1].set_ylabel("people\n(red = avoid)"); ax[1].set_xlabel("person–robot distance at last frame of the labelled clip (m)")
R = _SELF.parents[2] / "reports"; plt.tight_layout(); plt.savefig(R / "auroc_distance_p3.png", dpi=130)
json.dump({"bins": names, "avoid_per_bin": npos, "n_per_bin": nn, "res": res}, open(R / "auroc_distance_p3.json", "w"), indent=1, default=float)
