"""Pilot: old vs revised camera<->LiDAR association on tuning and evaluation recordings. Metrics separate SENSOR AGREEMENT (bearing/projection residuals between the two sensors, which the association itself optimises) from
INDEPENDENT checks (the survey's own person boxes and positions, which come from a different pipeline). No action labels are used anywhere; the held-out STARS/survey recordings are excluded; calibration and timing were tuned on the tuning
recordings only. Usage: python -m scand_hst.unify_pilot [--recs 25 63 99 28 74 81 106]"""
import argparse, json
import numpy as np, pandas as pd
from . import match_core as mc
from . import unify_assoc as A, unify_cues as C

TUNE, EVAL = [25, 63, 99], [28, 74, 81, 106]; GAP_S, HAND_M = 0.25, 1.0


def traj_from_ks(ks, observed_only=True):
    k = ks[ks.source == "observed"] if observed_only else ks
    return {int(t): (g.t_ns.values, g.x_odom.values, g.y_odom.values) for t, g in k.sort_values("t_ns").groupby("kf_track")}


def traj_from_old(old):
    return {int(t): (g.t_ns.values, g.ox.values, g.oy.values) for t, g in old.sort_values("t_ns").groupby("trk")}


def pos_at(tr, t, tol=0.3e9):
    ts, x, y = tr
    if t < ts[0] - tol or t > ts[-1] + tol: return None
    return float(np.interp(t, ts, x)), float(np.interp(t, ts, y))


def metrics(rec, links, cam, traj, prefix):
    ok = links[links.status == "linked"]; elig = cam.groupby("track").size(); elig = elig[elig >= 10]; lc = set(ok.cam_track) & set(elig.index)
    uid = A.assign_uid(links, elig.index, list(traj), prefix); persons = {}
    for (kind, t), u in uid.items(): persons.setdefault(u, {"c": set(), "l": set()})["c" if kind == "c" else "l"].add(t)
    lp = {u: v for u, v in persons.items() if v["c"] and v["l"]}
    # conflicts and risky hand-overs
    conf = hand = risky = 0; span = {l: (traj[l][0][0], traj[l][0][-1]) for l in traj}; ok_l = {int(l) for l in ok.lidar_track}
    for c, grp in ok.groupby("cam_track"):
        ls = sorted([int(l) for l in grp.lidar_track if int(l) in span], key=lambda l: span[l][0])
        for a, b in zip(ls[:-1], ls[1:]):
            ov = (min(span[a][1], span[b][1]) - max(span[a][0], span[b][0])) / 1e9
            if ov > 0.5: conf += 1
            else:
                hand += 1; t = span[b][0]; p = pos_at(traj[b], t)
                if p and any((pq := pos_at(traj[o], t, 0.2e9)) and np.hypot(pq[0] - p[0], pq[1] - p[1]) < HAND_M for o in ok_l - {a, b} if o in span and span[o][0] - 2e8 <= t <= span[o][1] + 2e8): risky += 1
    gaps = []; ctimes = cam.groupby("track").t_ns.apply(np.sort).to_dict()
    for u, v in lp.items():
        ts = np.concatenate([ctimes[c] for c in v["c"] if c in ctimes] + [traj[l][0] for l in v["l"] if l in traj]); ts = np.unique(ts)
        d = np.diff(ts) / 1e9; gaps += [x for x in d if x > GAP_S]
    n_all_lid = sum(1 for l in traj if len(traj[l][0]) >= 10)
    return {"cam_tracks_eligible": int(len(elig)), "cam_tracks_linked": int(len(lc)), "cam_track_coverage": float(len(lc) / max(len(elig), 1)), "cam_row_coverage": float(elig[list(lc)].sum() / max(elig.sum(), 1)) if lc else 0.0,
            "lidar_tracks_with_10plus_obs": int(n_all_lid), "lidar_tracks_linked": int(len(ok_l & {l for l in traj if len(traj[l][0]) >= 10})), "persons_with_both_sensors": int(len(lp)),
            "cam_tracks_per_person_mean": float(np.mean([len(v["c"]) for v in lp.values()])) if lp else None, "lidar_tracks_per_person_mean": float(np.mean([len(v["l"]) for v in lp.values()])) if lp else None,
            "time_conflicts": int(conf), "lidar_handovers": int(hand), "risky_handovers_near_other_person": int(risky), "gaps_over_0p25s": int(len(gaps)), "gap_median_s": float(np.median(gaps)) if gaps else None, "gap_p90_s": float(np.percentile(gaps, 90)) if gaps else None,
            "tracks_per_unified_identity": float((len(elig) + n_all_lid) / max(len({u for (k, t), u in uid.items() if (k == "c" and t in elig.index) or (k == "l" and len(traj.get(t, ([],))[0]) >= 10)}), 1))}


def survey_agreement(rec, links, traj, cam):
    """Independent check on survey recordings: for survey people whose own box confirms a camera track (IoU>=0.4 on >=3 frames), distance between the survey's position (PHALP-based, independent of our lidar and calibration)
    and the linked lidar track at the survey times. This is agreement with another estimate, not ground truth."""
    d = pd.read_json(A.REP / "match_validation_sns_rows.json"); d = d[d["clip"].str.startswith(f"{rec}_") & d.truth.notna()]
    if not len(d): return None
    ok = links[links.status == "linked"]; res = []; ntr = set(cam.track.unique())
    for r in d.itertuples():
        row = {"clip": r.clip, "person": r.person, "truth_in_pilot_boxes": int(r.truth) in ntr, "linked": False, "dist_med": None}
        rows = pd.read_parquet(mc.AL / f"sns_all/rows/{r.clip}.parquet") if hasattr(mc, "AL") else pd.read_parquet(A.WS / f"datasets/scand_stars_aligned/v0_pilot/sns_all/rows/{r.clip}.parquet")
        rr = rows[(rows.person_id == str(r.person)) & rows.track_present]; po = mc.robot_to_odom(rec, rr.bag_ns.values, rr[["robot_frame_x", "robot_frame_y"]].values)
        ls = [int(l) for l in ok[ok.cam_track == int(r.truth)].lidar_track if int(l) in traj]
        if ls:
            dist = []
            for t, p in zip(rr.bag_ns.values, po):
                for l in ls:
                    q = pos_at(traj[l], t, 0.2e9)
                    if q: dist.append(np.hypot(q[0] - p[0], q[1] - p[1])); break
            if len(dist) >= 3: row.update(linked=True, dist_med=float(np.median(dist)))
        res.append(row)
    R = pd.DataFrame(res); L = R[R.linked]
    return {"survey_people_with_box_confirmed_track": int(len(R)), "linked": int(len(L)), "linked_fraction": float(len(L) / len(R)), "median_of_person_median_dist_m": float(L.dist_med.median()) if len(L) else None,
            "p90_m": float(L.dist_med.quantile(.9)) if len(L) else None, "within_1p5m_fraction": float((L.dist_med <= 1.5).mean()) if len(L) else None}


def run(recs):
    out = {}; cal0, cal1 = A.calibration(), A.calibration_refit()
    for rec in recs:
        cam0, ks, old = A.load(rec); cam = cam0[(cam0.y1 - cam0.y0) >= 80]; res = {"role": "tuning" if rec in TUNE else "evaluation"}
        links = {"baseline": A.baseline_links(rec, cam, old)}; trajs = {"baseline": traj_from_old(old)}
        for nm, cal in (("jrmot_lite_start_cal", cal0), ("jrmot_lite_refit_cal", cal1)):
            p = A.frame_candidates(rec, cam, ks, cal); links[nm] = A.link_tracks(p, cam); trajs[nm] = traj_from_ks(ks)
        for nm in links:
            res[nm] = metrics(rec, links[nm], cam, trajs[nm], f"{nm[:3]}{rec}_")
            sv = survey_agreement(rec, links[nm], trajs[nm], cam)
            if sv: res[nm]["survey"] = sv
        d = A.UNI / f"rec{rec}"; d.mkdir(parents=True, exist_ok=True)
        for nm, lk in links.items(): lk.to_parquet(d / f"links_{nm}.parquet", index=False)
        pose = dict(np.load(A.BULK / f"rec{rec}/camera_pose.npz")); obs, uid = C.build(rec, cam0, ks, links["jrmot_lite_refit_cal"], pose, cal1); obs.to_parquet(d / "observations.parquet", index=False)
        c = obs[obs.source == "camera"]; pe = c[c.pose_detected]; m = np.isfinite(c.body_yaw_odom) & np.isfinite(c.traj_heading_odom) & (c.traj_speed_mps >= 0.6) & (c.link_status == "linked")
        mh = np.isfinite(c.head_yaw_odom) & np.isfinite(c.traj_heading_odom) & (c.traj_speed_mps >= 0.6) & (c.link_status == "linked")
        res["cue_checks"] = {"camera_rows": int(len(c)), "pose_rows": int(len(pe)), "bone_flag_rate": float(pe.bone_flag.mean()) if len(pe) else None, "head_yaw_jumps": int(c.head_yaw_jump.sum()), "body_yaw_jumps": int(c.body_yaw_jump.sum()),
                             "median_pose_second_diff_m": float(np.nanmedian(c.pose_second_diff_m)) if c.pose_second_diff_m.notna().any() else None, "body_vs_walking_within45": float((np.abs(C.wrap(c.body_yaw_odom - c.traj_heading_odom))[m] < np.pi / 4).mean()) if m.sum() else None,
                             "body_vs_walking_n": int(m.sum()), "head_vs_walking_within45": float((np.abs(C.wrap(c.head_yaw_odom - c.traj_heading_odom))[mh] < np.pi / 4).mean()) if mh.sum() else None, "head_vs_walking_n": int(mh.sum()),
                             "predicted_head_rows": int((c.head_filt_source == "predicted").sum()), "observed_head_rows": int((c.head_filt_source == "observed").sum())}
        out[rec] = res; print(rec, {k: (round(v["cam_track_coverage"], 2), v["time_conflicts"], v["risky_handovers_near_other_person"]) for k, v in res.items() if isinstance(v, dict) and "cam_track_coverage" in v}, flush=True)
    (A.REP / "unify_pilot.json").write_text(json.dumps(out, indent=1, default=float)); return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--recs", type=int, nargs="+", default=TUNE + EVAL); run(ap.parse_args().recs)
