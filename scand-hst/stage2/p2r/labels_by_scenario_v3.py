"""Labels per scenario: SURVEY (human majority vote, 399 people) vs HEURISTIC rule-v3 + veto, on the survey people and on the 3,672 heuristic-set people.
rule-v3 + veto = (rule-v2 OR head-on walker < 5 m) AND NOT (body facing cos < -0.5 or no body cue, or walking the robot's way). Survey people: rule-v2 from the
survey window (p2r_improve), geometry from the window (last 0.8 s); heuristic set: rule-v2 store labels, geometry from the camera track (classify_behaviour.robot_feats),
body/head yaw from the HMR2 track (retrack_vitdet tracks).
Groupings: approach (closing speed +-0.2 m/s), walking direction vs robot (standing < 0.3 m/s; same > 0.7; head-on < -0.7; crossing), body facing (+-0.5),
looked at robot (head or body within 60 deg of the bearing to the robot at any frame), distance at the last frame (0-2, 2-3, 3-4, 4-5, 5+ m).
Right panels: on the survey people, avoid in both / survey only / rule-v3+veto only; 'overlap' = both / (either label avoid), 'agree' = same label over all people.
Output reports/labels_by_scenario_v3.{png,csv}. Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; SNS_DIR=sns_native_all_filled PYTHONPATH=src:stage2 python stage2/p2r/labels_by_scenario_v3.py"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
from pathlib import Path
_s = Path("stage2/scenario_heuristic.py").read_text(); exec(_s.split("GA, GB, GC")[0].replace("Path(__file__)", 'Path("stage2/scenario_heuristic.py").resolve()'))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
# ---- survey people ----
def survey_angles():
    bfs = np.full(N, np.nan); look = np.full(N, np.inf)
    for i, (e, s_) in enumerate(zip(ee, ss)):
        p = z["pos"][e, s_, :, :2]; r = z["robot"][e, :, :2]; brg = np.arctan2(r[:, 1] - p[:, 1], r[:, 0] - p[:, 0])
        ob = np.where(bok[e, s_])[0]
        if len(ob): j = ob[-1]; bfs[i] = np.cos(bb[e, s_, j] - brg[j])
        for A in (bb[e, s_], hh[e, s_]):
            a = np.degrees(np.abs((A - brg + np.pi) % (2 * np.pi) - np.pi))
            if np.isfinite(a).any(): look[i] = min(look[i], np.nanmin(a))
    return bfs, look
bfS, lookS = survey_angles(); hoS = (pspd >= 0.3) & (cosv < -0.7)
v3S = ((rule.astype(bool) | (hoS & (dist < 5))) & ~(np.isnan(bfS) | (bfS < -0.5) | sameway)).astype(int)
def groups(close_, pspd_, cosv_, bf_, look_, dist_):
    return {"approach": {"toward robot": close_ > 0.2, "level": np.abs(close_) <= 0.2, "away from robot": close_ < -0.2},
            "walking direction vs robot": {"standing": pspd_ < 0.3, "same direction": (pspd_ >= 0.3) & (cosv_ > 0.7), "crossing": (pspd_ >= 0.3) & (np.abs(cosv_) <= 0.7), "head-on": (pspd_ >= 0.3) & (cosv_ < -0.7)},
            "body facing (±0.5)": {"facing robot": bf_ > 0.5, "sideways": np.abs(bf_) <= 0.5, "facing away": bf_ < -0.5, "no body cue": np.isnan(bf_)},
            "looked at robot (<60°, any frame)": {"looked": look_ < 60, "did not look": np.isfinite(look_) & (look_ >= 60), "no cue": ~np.isfinite(look_)},
            "distance at last frame": {"0-2 m": dist_ < 2, "2-3 m": (dist_ >= 2) & (dist_ < 3), "3-4 m": (dist_ >= 3) & (dist_ < 4), "4-5 m": (dist_ >= 4) & (dist_ < 5), "5+ m": dist_ >= 5}}
GS = groups(close, pspd, cosv, bfS, lookS, dist)
# ---- heuristic set (3,672) ----
import pandas as _pd
from scand_hst.mt.build_windows_vit import OUT_DEFAULT
from scand_hst.mt.classify_behaviour import robot_feats
from scand_hst.mt.retrack_vitdet import OUT as TRK
from common import load_store as _ls, split_indices as _si, target_nodes as _tn
zw = np.load(OUT_DEFAULT / "behaviour_windows.npz"); mw = _pd.read_parquet(OUT_DEFAULT / "behaviour_meta.parquet"); Bl = np.load(OUT_DEFAULT / "ft_eval" / "behaviour_latents.npz")
st_ = _ls(); sp_ = _si(st_); er, sl = [], []
for k in ("train", "dev"):
    r, p, _ = _tn(st_, sp_[k]); er += list(r); sl += list(p)
key = {(st_["episode"][r], int(st_["person_id"][r, p])): i for i, (r, p) in enumerate(zip(er, sl))}
miw = np.array([key.get((e, int(p)), -1) for e, p in zip(mw.episode, mw.person)]); okw = miw >= 0; yv2 = (Bl["yp"][okw] == 0)
RF = robot_feats(zw["target"], zw["rec"], zw["t0_ns"])[okw]; NW = int(okw.sum()); bfW = np.full(NW, np.nan); lookW = np.full(NW, np.inf); cache = {}
for j, i in enumerate(np.where(okw)[0]):
    rec = int(zw["rec"][i])
    if rec not in cache: d_ = _pd.read_parquet(TRK / f"rec{rec}" / "tracks.parquet"); cache[rec] = {k_: g_.sort_values("t_ns") for k_, g_ in d_.groupby("vtrack")}
    tr_ = cache[rec].get(int(zw["track"][i]))
    if tr_ is None: continue
    w = tr_[(tr_.t_ns >= zw["t0_ns"][i]) & (tr_.t_ns <= zw["t0_ns"][i] + int(1.8e9))]
    if len(w) == 0: continue
    brg = np.arctan2(w.rob_y.values - w.py.values, w.rob_x.values - w.px.values)
    for col in ("body_yaw", "head_yaw"):
        a = np.degrees(np.abs((w[col].values + w.rob_a.values - brg + np.pi) % (2 * np.pi) - np.pi))
        if np.isfinite(a).any(): lookW[j] = min(lookW[j], np.nanmin(a))
    wb = np.where(np.isfinite(w.body_yaw.values))[0]
    if len(wb): bfW[j] = np.cos(w.body_yaw.values[wb[-1]] + w.rob_a.values[wb[-1]] - brg[wb[-1]])
swW = (RF[:, 5] >= 0.3) & (RF[:, 11] > 0.7); hoW = (RF[:, 5] >= 0.3) & (RF[:, 11] < -0.7)
v3W = ((yv2 | (hoW & (RF[:, 0] < 5))) & ~(np.isnan(bfW) | (bfW < -0.5) | swW)).astype(int)
GW = groups(RF[:, 2], RF[:, 5], RF[:, 11], bfW, lookW, RF[:, 0])
rows = []
for gn in GS:
    for lab in GS[gn]:
        m = GS[gn][lab]; mw_ = GW[gn][lab]; s_ = y[m].astype(bool); v = v3S[m].astype(bool); both = int((s_ & v).sum()); either = int((s_ | v).sum())
        r2 = rule[m].astype(bool); both2 = int((s_ & r2).sum()); either2 = int((s_ | r2).sum())
        rows.append(dict(grouping=gn, group=lab, survey_n=int(m.sum()), survey_avoid=int(s_.sum()), survey_share=float(s_.mean()) if m.any() else np.nan,
                         v3_on_survey_avoid=int(v.sum()), v3_on_survey_share=float(v.mean()) if m.any() else np.nan, both=both, survey_only=int((s_ & ~v).sum()), v3_only=int((~s_ & v).sum()),
                         overlap=both / either if either else np.nan, agree=float((s_ == v).mean()) if m.any() else np.nan,
                         v2_on_survey_avoid=int(r2.sum()), v2_on_survey_share=float(r2.mean()) if m.any() else np.nan, overlap_v2=both2 / either2 if either2 else np.nan, F1_v2=2 * both2 / (s_.sum() + r2.sum()) if (s_.sum() + r2.sum()) else np.nan,
                         F1_v3=2 * both / (s_.sum() + v.sum()) if (s_.sum() + v.sum()) else np.nan,
                         heur_v2_avoid=int(yv2[mw_].sum()), heur_v2_share=float(yv2[mw_].mean()) if mw_.any() else np.nan,
                         heur_n=int(mw_.sum()), heur_v3_avoid=int(v3W[mw_].sum()), heur_v3_share=float(v3W[mw_].mean()) if mw_.any() else np.nan))
T = pd.DataFrame(rows); T.to_csv("reports/labels_by_scenario_v3.csv", index=False); pd.set_option("display.width", 250); print(T.round(3).to_string(index=False))
s_all = y.astype(bool); v_all = v3S.astype(bool); print(f"ALL survey: survey avoid {s_all.sum()}, v3 avoid {v_all.sum()}, both {(s_all & v_all).sum()}, overlap {(s_all & v_all).sum() / (s_all | v_all).sum():.2f}, agree {(s_all == v_all).mean():.2f} | heuristic set v3 avoid {v3W.sum()} of {NW}")
F1V2 = 2 * (y.astype(bool) & rule.astype(bool)).sum() / (y.sum() + rule.sum()); F1V3 = 2 * (y.astype(bool) & v3S.astype(bool)).sum() / (y.sum() + v3S.sum())
G = list(GS); fig, ax = plt.subplots(len(G), 2, figsize=(17, 4.4 * len(G)), gridspec_kw={"width_ratios": [1.6, 1]})
for r_, gn in enumerate(G):
    t = T[T.grouping == gn]; labs = list(t.group); x = np.arange(len(labs)); a = ax[r_, 0]; W = 0.17
    for k_, (col, cnt, c, lab) in enumerate((("survey_share", "survey_avoid", "#2ca02c", "SURVEY label, survey people"), ("v2_on_survey_share", "v2_on_survey_avoid", "#ff7f0e", f"rule-v2, same survey people (F1 vs survey {F1V2:.2f})"),
                                              ("v3_on_survey_share", "v3_on_survey_avoid", "#1f77b4", f"rule-v3 + veto, same survey people (F1 vs survey {F1V3:.2f})"), ("heur_v2_share", "heur_v2_avoid", "#fdbf6f", "rule-v2, 3,672 heuristic-set people"),
                                              ("heur_v3_share", "heur_v3_avoid", "#9ecae1", "rule-v3 + veto, 3,672 heuristic-set people"))):
        bars = a.bar(x + (k_ - 2) * W, t[col].fillna(0), W, color=c, label=lab if r_ == 0 else None)
        for bb_, n_ in zip(bars, t[cnt]): a.text(bb_.get_x() + bb_.get_width() / 2, bb_.get_height() + 0.01, str(int(n_)), ha="center", fontsize=6)
    a.set_xticks(x); a.set_xticklabels([f"{l}\nsurvey {sn} · heur. {hn}" for l, sn, hn in zip(labs, t.survey_n, t.heur_n)], fontsize=8); a.set_ylim(0, max(0.7, float(np.nanmax(t[["survey_share", "v2_on_survey_share", "v3_on_survey_share", "heur_v2_share", "heur_v3_share"]].values)) + 0.12))
    a.set_ylabel("share labelled avoid\n(numbers = avoid count)"); a.grid(axis="y", alpha=.3); a.set_title(f"{gn}: how many are labelled avoid", fontsize=10)
    if r_ == 0: a.legend(fontsize=8, loc="upper left")
    c_ = ax[r_, 1]; c_.bar(x, t.both, 0.6, color="#555", label="avoid in BOTH" if r_ == 0 else None)
    c_.bar(x, t.survey_only, 0.6, bottom=t.both, color="#2ca02c", label="SURVEY avoid only" if r_ == 0 else None); c_.bar(x, t.v3_only, 0.6, bottom=t.both + t.survey_only, color="#1f77b4", label=f"rule-v3 + veto avoid only  (overall F1 v3 {F1V3:.2f}, v2 {F1V2:.2f})" if r_ == 0 else None)
    for i, (bo, so, vo, f3, f2) in enumerate(zip(t.both, t.survey_only, t.v3_only, t.F1_v3, t.F1_v2)):
        c_.text(i, bo + so + vo + 0.5, ("F1 v3 " + (f"{f3:.2f}" if np.isfinite(f3) else "–") + "\nF1 v2 " + (f"{f2:.2f}" if np.isfinite(f2) else "–")), ha="center", fontsize=7.5)
    c_.set_xticks(x); c_.set_xticklabels(labs, fontsize=8); c_.set_ylabel("survey people"); c_.grid(axis="y", alpha=.3); c_.set_ylim(0, (t.both + t.survey_only + t.v3_only).max() * 1.3 + 2)
    c_.set_title(f"{gn}: survey vs rule-v3 + veto on the 399 survey people", fontsize=10)
    if r_ == 0: c_.legend(fontsize=8, loc="upper right")
fig.suptitle(f"Labels per scenario: SURVEY (399 people, {int(y.sum())} avoid) vs HEURISTIC rule-v2 ({int(rule.sum())} / {int(yv2.sum())} avoid) and rule-v3 + veto ({int(v3S.sum())} / {int(v3W.sum())} avoid) on the survey / {NW:,} heuristic-set people\n"
             f"F1 = agreement of the rule with the SURVEY label on avoid (2 x both / (survey avoid + rule avoid)); overall F1 rule-v3 + veto {2 * (y.astype(bool) & v3S.astype(bool)).sum() / (y.sum() + v3S.sum()):.2f}, rule-v2 {2 * (y.astype(bool) & rule.astype(bool)).sum() / (y.sum() + rule.sum()):.2f}", fontsize=10)
plt.tight_layout(rect=(0, 0, 1, 0.96)); plt.savefig("reports/labels_by_scenario_v3.png", dpi=115)
