"""Timeline windows (timeline_filled = labelled cohort people, timeline_extra = unlabelled people) scored by Hybrid + visual cues TRAINED ON rule-v3 + veto
(3,672 heuristic people, exactly as v3veto_transfer_survey.py: standardised LR C=0.3 balanced on the frozen hybrid_release_m latent + 12 camera cue
features; mean P(avoid) over encoder seeds 0-2), plus the rule-v3 + veto label of every window.
Camera cue features per window: the same 12 as classify_table.camera_feats (body/head yaw minus bearing to the robot at the last step and averaged, body minus
head, body minus walking direction), from the HMR2 body/head yaw of the v2_best box used for the person's position (same t_ns, nearest to the track position;
yaw in odom = yaw + rob_a), circularly interpolated at the 10 raw step times; missing yaw follows the training convention (nan -> 0 + rob_a).
People whose positions come from the SNS release (no camera track) have no yaw.
rule-v3 + veto per window: (rule-v2 on the first 10 of the 20 rows) OR (head-on walker: person speed >= 0.3 m/s, velocity cosine < -0.7, distance < 5 m;
velocities from the last 0.8 s) AND NOT (body facing cosine < -0.5 at the last HMR2 body observation inside the window, or no body observation, or walking
the robot's way: speed >= 0.3 and cosine > 0.7).
Threshold shown in the video: chosen on all 399 survey people for the seed-mean survey score (choose_thr, optimistic).
Output stage2a/timeline_{filled,extra}/scores_v3.csv (+ p_avoid, p_std, v3, rule_v2, headon, veto), stage2a/timeline_filled/v3_threshold.json.
Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; SNS_DIR=sns_native_all_filled PYTHONPATH=src:stage2 python stage2/timeline_v3_score.py"""
from pathlib import Path
_t = Path("stage2/v3veto_transfer_survey.py").read_text(); exec(_t.split("res = {}")[0])
from scand_hst.mt.classify_table import circ_interp
from scand_hst import match_core as mc
from p2r_data import rule_v2
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
from ours import labels as _lab, estimator as _est
D2 = (Path(__file__).resolve().parents[2] / "datasets/scand_stars_aligned"); TLD = D2 / "v1_stage2/timeline"; DTN = int(round(0.2569e9))

def yaw_tracks(obs):
    """per (clip, person): obs rows with HMR2 body/head yaw (odom) and robot pose, from the v2_best box nearest the track position on the same image."""
    out = {}; v2c = {}
    for (clip, p), o in obs.groupby(["clip", "person"]):
        o = o.sort_values("t_ns"); rec = int(clip.split("_")[0])
        if (o.src != "hmr2").all(): out[(clip, p)] = None; continue
        if rec not in v2c: v2c[rec] = pd.read_parquet(D2 / f"v2_best/rec{rec}/camera_people_best.parquet", columns=["t_ns", "ox", "oy", "body_yaw", "head_yaw", "rob_x", "rob_y", "rob_a"])
        m = o[["t_ns", "ox", "oy"]].merge(v2c[rec], on="t_ns", suffixes=("", "_2")); m["dd"] = np.hypot(m.ox - m.ox_2, m.oy - m.oy_2)
        m = m[m.dd < 0.6].sort_values("dd").drop_duplicates("t_ns").sort_values("t_ns")
        out[(clip, p)] = m if len(m) else None
    return out

def window_feats(w, zt, obs):
    YT = yaw_tracks(obs); N_ = len(w); F = np.zeros((N_, 12), np.float32); BF = np.full(N_, np.nan)
    ee_, ss_ = w.episode.values, w.slot.values
    for i, (clip, p, te) in enumerate(zip(w["clip"], w.person, w.t_end_ns)):
        rec = int(clip.split("_")[0]); ts = te - (9 - np.arange(10)) * DTN; x_, y_, a_ = mc.pose_at(rec, ts.astype(float))
        e, s_ = ee_[i], ss_[i]; c0, s0 = np.cos(a_[0]), np.sin(a_[0])
        # person positions at the 10 raw steps (odom) from the window rows (rows 0,2,..,18 of the 20 = raw steps after interp_pose)
        q = zt["pos"][e, s_, ::2, :2].astype(float); px = x_[0] + c0 * q[:, 0] - s0 * q[:, 1]; py = y_[0] + s0 * q[:, 0] + c0 * q[:, 1]
        g = YT.get((clip, p)); tg = ts * 1e-9
        if g is not None:
            t = g.t_ns.values * 1e-9; by = circ_interp(tg, t, np.nan_to_num(g.body_yaw.values) + g.rob_a.values); hy = circ_interp(tg, t, np.nan_to_num(g.head_yaw.values) + g.rob_a.values)
            inw = g[(g.t_ns >= ts[0]) & (g.t_ns <= te) & np.isfinite(g.body_yaw)]
            if len(inw):
                r_ = inw.iloc[-1]; pj = np.array([np.interp(r_.t_ns, ts, px), np.interp(r_.t_ns, ts, py)])
                BF[i] = np.cos(r_.body_yaw + r_.rob_a - np.arctan2(r_.rob_y - pj[1], r_.rob_x - pj[0]))
        else: by = a_.copy(); hy = a_.copy()
        brg = np.arctan2(y_ - py, x_ - px); walk = np.arctan2(py[-1] - py[-5], px[-1] - px[-5]); rb, rh = by - brg, hy - brg
        F[i] = [np.cos(rb[-1]), np.sin(rb[-1]), np.cos(rh[-1]), np.sin(rh[-1]), np.cos(rb).mean(), np.sin(rb).mean(), np.cos(rh).mean(), np.sin(rh).mean(),
                np.cos(by[-1] - hy[-1]), np.sin(by[-1] - hy[-1]), np.cos(by[-1] - walk), np.sin(by[-1] - walk)]
    return F, BF

def rule_v3(w, zt, BF):
    ee_, ss_ = w.episode.values, w.slot.values; N_ = len(w); r2 = np.zeros(N_, bool); ho = np.zeros(N_, bool); sw = np.zeros(N_, bool); SP = np.zeros(N_); CV = np.zeros(N_); DD = np.zeros(N_)
    for i, (e, s_) in enumerate(zip(ee_, ss_)):
        r = zt["robot"][e, :, :2].astype(float); p = zt["pos"][e, s_, :, :2].astype(float); t = zt["t_s"][e].astype(float)
        r2[i] = rule_v2(r[None, :10], p[None, :10])[0]
        k = int(np.where(t >= t[-1] - 0.8)[0][0]); dt = t[-1] - t[k]; pv = (p[-1] - p[k]) / dt; rv = (r[-1] - r[k]) / dt; d = np.linalg.norm(p[-1] - r[-1])
        sp = np.linalg.norm(pv); cv_ = (pv @ rv) / (sp * np.linalg.norm(rv) + 1e-6); ho[i] = (sp >= 0.3) & (cv_ < -0.7) & (d < 5); sw[i] = (sp >= 0.3) & (cv_ > 0.7); SP[i], CV[i], DD[i] = sp, cv_, d
    veto = np.isnan(BF) | (BF < -0.5) | sw
    v3 = _lab.rule_v3_veto(r2, SP, CV, DD, BF)
    return v3, r2.astype(int), ho.astype(int), veto.astype(int)

# models: fitted on the 3,672 heuristic people with rule-v3 + veto labels
MODS = []
for k in range(3):
    Xw = np.hstack([ldw("hybrid_release_m", k), CUEW]); MODS.append(_est.make_classifier().fit(Xw, yv3))
# threshold from the survey (seed-mean score on all 399, optimistic)
ssv = np.mean([MODS[k].predict_proba(np.hstack([np.load(OUT / f"hybrid_release_m_s{k}" / "human_latents_sns_native_all_filled.npy"), CUES]))[:, 1] for k in range(3)], 0)
thr = float(choose_thr(ssv, y)); print("survey-chosen threshold (all 399, seed-mean)", round(thr, 3), "F1 there", round(f1(y, (ssv >= thr).astype(int)), 3))
json.dump({"threshold_all399": thr}, open(OUT / "timeline_filled/v3_threshold.json", "w"))
for name, obsf in (("timeline_filled", "obs.parquet"), ("timeline_extra", "obs_extra.parquet")):
    w = pd.read_csv(OUT / name / "windows.csv"); zt = np.load(OUT / name / "sns_test_v1.npz"); obs = pd.read_parquet(TLD / obsf)
    if "src" not in obs: obs["src"] = "hmr2"
    Fw, BF = window_feats(w, zt, obs); v3, r2, ho, ve = rule_v3(w, zt, BF)
    S = np.stack([MODS[k].predict_proba(np.hstack([np.load(OUT / f"hybrid_release_m_s{k}" / f"human_latents_{name}.npy"), Fw]))[:, 1] for k in range(3)])
    w["p_avoid"] = S.mean(0); w["p_std"] = S.std(0); w["v3"] = v3; w["rule_v2"] = r2; w["headon"] = ho; w["veto"] = ve; w["body_facing"] = BF
    w.to_csv(OUT / name / "scores_v3.csv", index=False)
    print(name, len(w), "windows | mean P", w.p_avoid.mean().round(3), "| share >= thr", (w.p_avoid >= thr).mean().round(3), "| v3 avoid share", w.v3.mean().round(3), "| no body cue", np.isnan(BF).mean().round(3))
