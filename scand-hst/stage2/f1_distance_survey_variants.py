"""Survey people (399, human labels), person->robot avoid F1 vs distance: STARS vs STARS + HST forecast vs STARS + visual cues.
All three: survey-label LR on frozen seed-0 STARS latents (p2r_improve run_lr: 5 recording-grouped folds, C by inner leave-one-recording-out,
threshold from training recordings, class_weight balanced). Visual cues = cue_feats10 (head/body yaw vs heading and vs bearing to robot) + observed shares (as p2r_facing.py).
STARS + forecast latent = stars_fc_s0 on the survey windows extended with the HST forecast (timeline_fc_build.py FC_DIR=sns_native_all_filled; abl_embed.py).
Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; SNS_DIR=sns_native_all_filled PYTHONPATH=src:stage2 python stage2/f1_distance_survey_variants.py"""
import json
from pathlib import Path
src = (Path(__file__).parent / "p2r_improve.py").read_text(); head = src[: src.index("res = {}")]
ns = {"__file__": str(Path(__file__).parent / "p2r_improve.py")}; exec(compile(head, "p2r_improve_head", "exec"), ns); globals().update(ns)
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
from ours.cues import cue_feats10
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ee, ss = meta.episode.values, meta.slot.values
cz = np.load(OUT / "sns_native_all_filled/cues.npz"); hh, bb = cz["head"], cz["body"]; hok, bok = np.isfinite(hh), np.isfinite(bb)
F10 = cue_feats10(np.nan_to_num(hh), np.nan_to_num(bb), hok, bok, np.nan_to_num(z["pos"]), z["robot"][:, None])
CUE = np.hstack([F10[ee, ss], hok[ee, ss].mean(-1)[:, None], bok[ee, ss].mean(-1)[:, None]]).astype(np.float64)
FCL = np.load(OUT.parent.parent / "v1_stage2_fc/stage2a/stars_fc_s0/human_latents_sns_native_all_filled.npy")
fcm = pd.read_csv(OUT.parent.parent / "v1_stage2_fc/stage2a/sns_native_all_filled/people.csv"); assert (fcm.episode.values == ee).all() and (fcm.slot.values == ss).all()
S0 = LAT["STARS"][0]
d = np.linalg.norm(z["pos"][ee, ss, -1, :2] - z["robot"][ee, -1, :2], axis=1)
edges = np.array([0, 2, 3, 4, 5, 6, 8, 100]); b = np.digitize(d, edges) - 1
names = [f"{edges[i]:g}–{edges[i+1]:g}" for i in range(6)] + ["8+"]
import os
ONLY = [x for x in os.environ.get("ONLY", "").split(",") if x]
NSEED = int(os.environ.get("NSEED", "1"))   # NSEED=3: STARS-based variants scored separately for encoder seeds 0-2 (mean line, min-max band); forecast exists for seed 0 only


def sns_heuristic():
    """SocialNav-SUB's own rule-based baseline (socialnavsub/run_heuristic.py, compute_obstructing_path + build_answers_for_person):
    q_person_action = 'avoiding' iff the segment person-first -> person-last position intersects the segment robot-start -> goal (first frame).
    Applied to the released localized coordinates (prompts/<clip>/<clip>_localized_obj_coords.json: people and goal_position in the robot frame of
    the first step) instead of re-detecting circles in the BEV images; same orientation test (strict crossing)."""
    SNSD = (Path(__file__).resolve().parents[2] / "datasets/socialnav_sub/data/prompts")
    def orient(a, b, c): return (b[1] - a[1]) * (c[0] - b[0]) - (b[0] - a[0]) * (c[1] - b[1])
    def inter(p1, p2, p3, p4):
        o1, o2, o3, o4 = orient(p1, p2, p3), orient(p1, p2, p4), orient(p3, p4, p1), orient(p3, p4, p2)
        return bool(o1 != 0 and o2 != 0 and o3 != 0 and o4 != 0 and (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0))
    out = np.zeros(len(meta), int); cache = {}
    for i, (c, pid) in enumerate(zip(meta["clip"], meta.person.astype(int))):
        if c not in cache: cache[c] = json.loads((SNSD / c / f"{c}_localized_obj_coords.json").read_text())
        L = cache[c]; g = (float(L["goal_position"]["center_x"]), float(L["goal_position"]["center_y"]))
        tid = [t for t, l in L["tracking_id_to_annotated_label_id"].items() if int(l) == pid][0]
        tr = sorted(L["track_id_to_object_trajectory"][tid], key=lambda d_: d_["timestep"])
        p0, p1 = (float(tr[0]["center_x"]), float(tr[0]["center_y"])), (float(tr[-1]["center_x"]), float(tr[-1]["center_y"]))
        out[i] = int(inter((0.0, 0.0), g, p0, p1))
    return out


SNSH = sns_heuristic(); print("SNS heuristic: called avoid", int(SNSH.sum()), "of", len(SNSH))   # e.g. ONLY="STARS,STARS + visual cues" -> only those lines (+ coin flip), saved with suffix _only
MK = {"STARS": lambda: [run_lr([LAT["STARS"][k]]) for k in range(NSEED)], "STARS + HST forecast": lambda: [run_lr([FCL])],
      "STARS + visual cues": lambda: [run_lr([np.hstack([LAT["STARS"][k], CUE])]) for k in range(NSEED)], "rule-v2 (reference)": lambda: [run_fixed(rule)],
      "SNS heuristic: path crossing (reference)": lambda: [(SNSH.astype(float), SNSH)]}
runs = {k: f() for k, f in MK.items() if not ONLY or k in ONLY}
sty = {"STARS": ("#1f77b4", "-", "o"), "STARS + HST forecast": ("#ff7f0e", "--", "s"), "STARS + visual cues": ("#2ca02c", "-.", "^"), "rule-v2 (reference)": ("#777", ":", "."),
       "SNS heuristic: path crossing (reference)": ("#8c564b", ":", "P")}
fig, ax = plt.subplots(2, 1, figsize=(7.8, 7), gridspec_kw={"height_ratios": [3, 1]}, sharex=True); res = {}
far = d >= 3
for n, lst in runs.items():
    FB = np.array([[f1(y[b == i], pr[b == i]) if y[b == i].sum() > 0 else np.nan for i in range(7)] for sc, pr in lst]); FA = np.array([f1(y, pr) for sc, pr in lst])
    sc, pr = lst[0]; ci = np.percentile([f1(y[i], pr[i]) for i in BI], [2.5, 97.5])
    res[n] = {"n_seeds": len(lst), "F1_per_seed": FA.tolist(), "F1_all": float(FA.mean()), "F1_sd": float(FA.std(ddof=1)) if len(lst) > 1 else None, "ci_seed0": [float(c) for c in ci],
              "AUROC_per_seed": [float(roc_auc_score(y, s_)) for s_, _ in lst], "bins": np.nanmean(FB, 0).tolist(), "bins_per_seed": FB.tolist(),
              "far_caught": [int(((p_ == 1) & (y == 1) & far).sum()) for _, p_ in lst], "far_false_alarms": [int(((p_ == 1) & (y == 0) & far).sum()) for _, p_ in lst],
              "tp_fp_fn_seed0": [int(((pr == 1) & (y == 1)).sum()), int(((pr == 1) & (y == 0)).sum()), int(((pr == 0) & (y == 1)).sum())]}
    print(f"{n:42s} F1 {FA.mean():.3f}" + (f" ± {FA.std(ddof=1):.3f} {np.round(FA, 3).tolist()}" if len(lst) > 1 else f" [{ci[0]:.2f},{ci[1]:.2f}]"), "AUROC", np.round(res[n]["AUROC_per_seed"], 3).tolist(), np.round(np.nanmean(FB, 0), 2), "far caught", res[n]["far_caught"], "FA", res[n]["far_false_alarms"])
    lab = (f"{n}  F1 {FA.mean():.2f} \u00b1 {FA.std(ddof=1):.2f} (seeds 0\u2013{len(lst) - 1})" if len(lst) > 1 else f"{n}  F1 {FA[0]:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]")
    ax[0].plot(range(7), np.nanmean(FB, 0), marker=sty[n][2], color=sty[n][0], ls=sty[n][1], ms=7, label=lab)
    if len(lst) > 1: ax[0].fill_between(range(7), np.nanmin(FB, 0), np.nanmax(FB, 0), color=sty[n][0], alpha=0.12, lw=0)
npos = [int(((b == i) & (y == 1)).sum()) for i in range(7)]; nn = [int((b == i).sum()) for i in range(7)]
# coin flip: each person called avoid with probability 0.5, independent of everything; 2000 simulated runs (mean and 5-95% band)
rg = np.random.default_rng(0); flips = rg.random((2000, len(y))) < 0.5
cf_all = np.array([f1(y, f.astype(int)) for f in flips])
cf = np.array([[f1(y[b == i], f[b == i].astype(int)) if y[b == i].sum() > 0 else np.nan for i in range(7)] for f in flips])
cm, clo, chi = np.nanmean(cf, 0), np.nanpercentile(cf, 5, 0), np.nanpercentile(cf, 95, 0)
ax[0].fill_between(range(7), clo, chi, color="#000", alpha=0.08, lw=0)
ax[0].plot(range(7), cm, color="#000", ls="-", lw=1, marker="x", ms=6, label=f"coin flip (50% avoid)  F1 {cf_all.mean():.2f} [{np.percentile(cf_all, 5):.2f}, {np.percentile(cf_all, 95):.2f}]")
ax[0].legend(fontsize=8)
res["coin flip"] = {"F1_all_mean": float(cf_all.mean()), "F1_all_5_95": [float(np.percentile(cf_all, 5)), float(np.percentile(cf_all, 95))], "bins_mean": cm.tolist(), "bins_5": clo.tolist(), "bins_95": chi.tolist()}
print("coin flip all", round(cf_all.mean(), 3), "bins", np.round(cm, 2), "5%", np.round(clo, 2), "95%", np.round(chi, 2))
ax[1].bar(range(7), nn, color="#ccc"); ax[1].bar(range(7), npos, color="#d62728")
for i in range(7):
    ax[1].text(i, nn[i], f"{npos[i]}/{nn[i]}", ha="center", va="bottom", fontsize=8)
    if npos[i] == 0: ax[0].text(i, 0.03, "no avoid\nlabels", ha="center", fontsize=7, color="#666")
SEEDTXT = f"seeds 0\u2013{NSEED - 1}: line = mean, shaded = range" if NSEED > 1 else "seed 0"
ax[0].set_title(f"Person→robot avoid: F1 by distance, SURVEY labels ({len(y)} people, {int(y.sum())} avoid)\nsurvey-label LR on frozen STARS latent ({SEEDTXT})\n5-fold recording-grouped CV; thresholds and C from training recordings\n[ ] = clip-bootstrap 95% CI (single runs); grey band = coin flip 5\u201395%", fontsize=9.5)
ax[0].set_ylabel("F1 (avoid)"); ax[0].set_ylim(-0.02, 1.0); ax[0].grid(alpha=.3); ax[0].legend(fontsize=8)
ax[1].set_ylabel("people\n(red = avoid)"); ax[1].set_ylim(0, max(nn) * 1.18); ax[1].set_xticks(range(7)); ax[1].set_xticklabels(names)
ax[1].set_xlabel("person–robot distance at last frame of the labelled clip (m)")
R = Path(__file__).resolve().parent.parent / "reports"
SUF = ("_only_" + "_".join(k.split()[-1] for k in ONLY) if ONLY else "") + (f"_{NSEED}seeds" if NSEED > 1 else "")
plt.tight_layout(); plt.savefig(R / f"f1_vs_distance_survey_stars_variants{SUF}.png", dpi=130)
json.dump({"avoid_per_bin": npos, "n_per_bin": nn, "res": res}, open(R / f"f1_vs_distance_survey_stars_variants{SUF}.json", "w"), indent=1, default=float)
