"""Compare LiDAR pedestrian detectors on the SAME SCAND scans and camera boxes: VoxelNeXt (existing v1_bulk/lidar_det.parquet, nuScenes weights, 10 sweeps) and CODa-16 PV-RCNN (coda_detect.py, single scan).
Evidence = YOLO12m boxes (height >= 80 px, conf >= EVID_CONF) at camera frames inside the windows; evidence, not ground truth. Each detector's detections (score >= THR) are paired with the evidence boxes by the SAME image-overlap rule (cam_lidar_pair: person-sized projected box,
Hungarian on IoU, IoU >= 0.3, scan within 50 ms) and tracked by the SAME Kalman tracker (unify_lidar constants), so differences come from the detectors.
Subcommands:  prep   -> windows/<rec>/{evidence.parquet, pairs_<det>.parquet, tracks_<det>.parquet}
              report -> reports/cam_lidar/coda/{summary.json, summary.md, overlap_*.jpg, only_*.jpg}  (needs hmr2 outputs for the position part)
Usage: python -m scand_hst.lidar_det_compare prep|report"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
from . import match_core as mc, unify_assoc as A
from .unify_review_set import proj_box
from .unify_lidar import Trk, SCORE_MIN, GATE_D2, GATE_M, N_INIT, INIT_WIN, MAX_AGE
from .cam_lidar_pair import iou

REP = A.REP / "cam_lidar/coda"; W = A.UNI.parent / "v1_lidarcmp/windows"; WINDOWS = [(101, 1636845050493625600), (129, 1637942426189704448), (34, 1636482147109165568)]; LEN = 30_000_000_000
THR = 0.3; EVID_CONF = 0.5; DT_MAX = 50e6; IOU_MIN = 0.3


def coda_dets(rec, t0):
    d = pd.read_parquet(REP / f"coda16_rec{rec}.parquet"); d = d[d.cls == "Pedestrian"].copy(); x, y, a = mc.pose_at(rec, d.t_ns.values.astype(float))
    d["ox"] = x + np.cos(a) * d.x - np.sin(a) * d.y; d["oy"] = y + np.sin(a) * d.x + np.cos(a) * d.y; d["xr"], d["yr"] = d.x, d.y; return d.reset_index(drop=True)


def vox_dets(rec, t0):
    d = pd.read_parquet(A.BULK / f"rec{rec}/lidar_det.parquet"); d = d[(d.t_ns >= t0) & (d.t_ns < t0 + LEN)].copy(); d["xr"], d["yr"] = A.to_robot(rec, d.t_ns.values, d.ox.values, d.oy.values) if False else (np.nan, np.nan)
    for t, g in d.groupby("t_ns"):
        xr, yr = A.to_robot(rec, int(t), g.ox.values, g.oy.values); d.loc[g.index, "xr"], d.loc[g.index, "yr"] = xr, yr
    return d.reset_index(drop=True)


def track(det):
    """same tracker as unify_lidar.run on a detection table (scan, t_ns, ox, oy); returns kf_track (int) and confirmed_final per row."""
    det = det.reset_index(drop=True); scan_id = det.groupby("t_ns").ngroup(); trks, nid, kf = [], 0, np.full(len(det), -1); conf = {}
    for k in sorted(scan_id.unique()):
        g = det[scan_id == k]; t = int(g.t_ns.iloc[0]); Z = g[["ox", "oy"]].values; idx = g.index.values
        for tr in trks: tr.predict(t); tr.age += 1
        pairs = []
        if trks and len(Z):
            C = np.full((len(trks), len(Z)), 1e6)
            for i, tr in enumerate(trks):
                S = np.linalg.inv(tr.S()); d = Z - tr.x[:2]; d2 = np.einsum("ni,ij,nj->n", d, S, d); ok = (d2 <= GATE_D2) & (np.linalg.norm(d, axis=1) <= GATE_M); C[i, ok] = d2[ok]
            r, c = linear_sum_assignment(C); pairs = [(i, j) for i, j in zip(r, c) if C[i, j] < 1e5]
        mi, mj = {i: j for i, j in pairs}, {j: i for i, j in pairs}
        for i, tr in enumerate(trks):
            if i in mi: tr.update(Z[mi[i]]); kf[idx[mi[i]]] = tr.id
            else: tr.miss += 1
        for j in range(len(Z)):
            if j not in mj: trks.append(Trk(nid, Z[j], t, k)); kf[idx[j]] = nid; nid += 1
        for tr in trks:
            if not tr.confirmed and tr.hits >= N_INIT: tr.confirmed = True
            conf[tr.id] = conf.get(tr.id, False) or tr.confirmed
        trks = [tr for tr in trks if not ((not tr.confirmed and (tr.age > INIT_WIN and tr.hits < N_INIT)) or tr.miss > MAX_AGE)]
    return kf, np.array([conf.get(int(t), False) for t in kf])


def evidence(rec, t0):
    c = pd.read_parquet(A.BULK / f"rec{rec}/camera_people.parquet"); c["cam_row"] = np.arange(len(c)); c = c[((c.y1 - c.y0) >= 80) & (c.conf >= EVID_CONF) & (c.t_ns >= t0) & (c.t_ns < t0 + LEN)]; return c.reset_index(drop=True)


def pair(rec, ev, det, cal):
    """frame-level pairing evidence boxes <-> detections (rows of det); returns DataFrame with cam_row, det_idx, iou, dt_ms."""
    sc = det.groupby("t_ns").apply(lambda g: g.index.values).to_dict(); tt = np.array(sorted(sc)); rows = []
    for fr, g in ev.groupby("frame"):
        t = int(g.t_ns.iloc[0]); j = int(np.argmin(np.abs(tt - t)))
        if abs(tt[j] - t) > DT_MAX: continue
        ix = sc[tt[j]]; s = det.loc[ix]; xr, yr = A.to_robot(rec, t, s.ox.values, s.oy.values); pb = [proj_box(cal, float(a), float(b)) for a, b in zip(xr, yr)]; ok = [i for i, p in enumerate(pb) if p is not None]
        if not ok: continue
        M = np.zeros((len(g), len(ok)))
        for a, (_, c) in enumerate(g.iterrows()):
            for b, i in enumerate(ok): M[a, b] = iou((c.x0, c.y0, c.x1, c.y1), pb[i])
        ri, ci = linear_sum_assignment(-M)
        for a, b in zip(ri, ci):
            if M[a, b] >= IOU_MIN: rows.append((int(g.cam_row.iloc[a]), int(ix[ok[b]]), float(M[a, b]), (tt[j] - t) / 1e6, float(xr[ok[b]]), float(yr[ok[b]])))
    return pd.DataFrame(rows, columns=["cam_row", "det_idx", "iou", "dt_ms", "lid_xr", "lid_yr"])


def prep():
    cal = A.calibration_refit()
    for rec, t0 in WINDOWS:
        d = W / f"rec{rec}"; d.mkdir(parents=True, exist_ok=True); ev = evidence(rec, t0); ev.to_parquet(d / "evidence.parquet"); dets = {"coda": coda_dets(rec, t0), "vox": vox_dets(rec, t0)}
        for name, det in dets.items():
            for thr in (0.3, 0.5):
                s = det[det.score >= thr].reset_index(drop=True); kf, cf = track(s); s["kf_track"], s["confirmed"] = kf, cf; p = pair(rec, ev, s, cal)
                s.to_parquet(d / f"dets_{name}_{thr}.parquet"); p.to_parquet(d / f"pairs_{name}_{thr}.parquet")
                print(f"rec {rec} {name} thr {thr}: dets {len(s)} ({len(s) / s.t_ns.nunique():.1f}/scan), tracks {s.kf_track.nunique()}, evidence boxes {len(ev)}, paired {len(p)} ({len(p) / len(ev):.0%})", flush=True)




def load_window(rec, thr):
    d = W / f"rec{rec}"; ev = pd.read_parquet(d / "evidence.parquet"); out = {"ev": ev, "hmr2": pd.read_parquet(d / "hmr2.parquet")}
    for n in ("coda", "vox"): out[n] = pd.read_parquet(d / f"dets_{n}_{thr}.parquet"); out["p_" + n] = pd.read_parquet(d / f"pairs_{n}_{thr}.parquet")
    return out


def bev_overlap(rec, a, b, dmax=0.75):
    """per scan one-to-one match of detections (odom centres) of two detectors; counts both / a_only / b_only."""
    both = 0; ts = sorted(set(a.t_ns) & set(b.t_ns))
    ga, gb = {t: g for t, g in a.groupby("t_ns")}, {t: g for t, g in b.groupby("t_ns")}
    for t in ts:
        D = np.hypot(ga[t].ox.values[:, None] - gb[t].ox.values[None], ga[t].oy.values[:, None] - gb[t].oy.values[None]); r, c = linear_sum_assignment(D); both += int(sum(D[i, j] <= dmax for i, j in zip(r, c)))
    na, nb = int(a.t_ns.isin(ts).sum()), int(b.t_ns.isin(ts).sum()); return dict(both=both, a_only=na - both, b_only=nb - both, scans=len(ts))


def continuity(ev, pairs, dets):
    """camera persons = ByteTrack ids with >= 5 evidence boxes; per detector: matched frames, single dominant detector track with >= 5 of them, distinct ids, switches."""
    m = pairs.merge(ev[["cam_row", "track", "t_ns"]], on="cam_row").merge(dets[["kf_track", "confirmed"]].reset_index().rename(columns={"index": "det_idx"}), on="det_idx"); res = dict(persons=0, persons_matched5=0, persons_single_id5=0, ids_per_person=[], switches=0, matched_frames=0)
    for tr, g in ev.groupby("track"):
        if len(g) < 5: continue
        res["persons"] += 1; mm = m[m.track == tr].sort_values("t_ns")
        if len(mm) >= 5: res["persons_matched5"] += 1
        if len(mm):
            ids = mm.kf_track.values; vc = pd.Series(ids).value_counts(); res["ids_per_person"].append(int(len(vc))); res["switches"] += int((ids[1:] != ids[:-1]).sum()); res["matched_frames"] += len(mm)
            if vc.iloc[0] >= 5: res["persons_single_id5"] += 1
    res["mean_ids_per_matched_person"] = float(np.mean(res["ids_per_person"])) if res["ids_per_person"] else None; del res["ids_per_person"]; return res


def report(thr=0.3):
    cal3 = mc._lidar_cal(); summ = {"thr": thr, "windows": [dict(rec=r, t0=t) for r, t in WINDOWS]}; tot = dict(both=0, coda_only=0, vox_only=0, neither=0); by_rng = {}; ovl = dict(both=0, a_only=0, b_only=0, scans=0); sup = {"coda": [0, 0], "vox": [0, 0]}; trk = {"coda": dict(tracks=0, tracks5=0, tracks5_supported=0), "vox": dict(tracks=0, tracks5=0, tracks5_supported=0)}
    cont = {"coda": dict(persons=0, persons_matched5=0, persons_single_id5=0, switches=0, matched_frames=0), "vox": dict(persons=0, persons_matched5=0, persons_single_id5=0, switches=0, matched_frames=0)}; rows = []; ex = []
    from .calib_k import backproject, K
    for rec, t0 in WINDOWS:
        w = load_window(rec, thr); ev = w["ev"].copy(); fx, fy = backproject(cal3, ev.foot_u.values, ev.foot_v.values); ev["foot_range"] = np.hypot(np.array(fx).ravel(), np.array(fy).ravel())
        fc, fv = set(w["p_coda"].cam_row), set(w["p_vox"].cam_row); ev["f_coda"], ev["f_vox"] = ev.cam_row.isin(fc), ev.cam_row.isin(fv)
        for lab, sel in (("both", ev.f_coda & ev.f_vox), ("coda_only", ev.f_coda & ~ev.f_vox), ("vox_only", ~ev.f_coda & ev.f_vox), ("neither", ~ev.f_coda & ~ev.f_vox)):
            tot[lab] += int(sel.sum())
            for bn, (lo, hi) in {"<5": (0, 5), "5-10": (5, 10), "10+": (10, 1e3)}.items(): by_rng.setdefault(bn, dict(both=0, coda_only=0, vox_only=0, neither=0))[lab] += int((sel & (ev.foot_range >= lo) & (ev.foot_range < hi)).sum())
        o = bev_overlap(rec, w["coda"], w["vox"]); [ovl.__setitem__(k, ovl[k] + o[k]) for k in ovl]
        for n in ("coda", "vox"):
            d = w[n]; d_sup = d.index.isin(w["p_" + n].det_idx); infov = (d.xr > 0.5) & (np.abs(np.rad2deg(np.arctan2(d.yr, d.xr))) < A.FOV_DEG) & (np.hypot(d.xr, d.yr) <= 15); sup[n][0] += int((d_sup & infov).sum()); sup[n][1] += int(infov.sum())
            cnt = d[d.confirmed].groupby("kf_track").size(); trk[n]["tracks"] += int(d.kf_track.nunique()); trk[n]["tracks5"] += int((cnt >= 5).sum()); sc = d[d_sup & d.confirmed].groupby("kf_track").size(); trk[n]["tracks5_supported"] += int((sc >= 5).sum())
            c = continuity(ev, w["p_" + n], d)
            for k in cont[n]: cont[n][k] += c[k]
        # positions on frames matched by BOTH detectors
        h = w["hmr2"]; ev2 = ev.merge(h, on="cam_row", how="left"); both = ev2[ev2.f_coda & ev2.f_vox].set_index("cam_row"); pc = w["p_coda"].set_index("cam_row"); pv = w["p_vox"].set_index("cam_row")
        hh, pitch, yaw = cal3; k = K["fx"] / both.f_virt.values; X, Y, Z = both.tx.values + both.pel_x.values, both.ty.values + both.pel_y.values, k * both.tz.values + both.pel_z.values; xr = -Y * np.sin(pitch) + Z * np.cos(pitch); yr = -X
        both = both.assign(h_rx=np.cos(yaw) * xr - np.sin(yaw) * yr, h_ry=np.sin(yaw) * xr + np.cos(yaw) * yr)
        fpx, fpy = (np.array(a).ravel() for a in backproject(cal3, both.foot_u.values, both.foot_v.values)); okfp = np.isfinite(fpx) & ~both.truncated_bottom.values.astype(bool) & (np.hypot(fpx, fpy) <= 30); both = both.assign(f_rx=np.where(okfp, fpx, np.nan), f_ry=np.where(okfp, fpy, np.nan))
        for cr, r in both.iterrows():
            for n, p in (("coda", pc), ("vox", pv)):
                q = p.loc[cr]; rows.append(dict(rec=rec, cam_row=cr, det=n, lid_xr=q.lid_xr, lid_yr=q.lid_yr, iou=q.iou, fp_fwd=r.f_rx - q.lid_xr, fp_lat=r.f_ry - q.lid_yr, h_fwd=r.h_rx - q.lid_xr, h_lat=r.h_ry - q.lid_yr, other_dist=float(np.hypot(pc.loc[cr].lid_xr - pv.loc[cr].lid_xr, pc.loc[cr].lid_yr - pv.loc[cr].lid_yr))))
        ev["rec"] = rec; ex.append(ev)
    ev_all = pd.concat(ex, ignore_index=True); P = pd.DataFrame(rows)
    for m in ("fp", "h"): P[f"{m}_err"] = np.hypot(P[f"{m}_fwd"], P[f"{m}_lat"])
    P["range_m"] = np.hypot(P.lid_xr, P.lid_yr); P.to_parquet(REP / f"position_obs_thr{thr}.parquet")
    def pst(x, m): e = x[f"{m}_err"].dropna(); return dict(n=int(len(e)), median=float(e.median()), p90=float(e.quantile(.9)), fwd_median=float(x[f"{m}_fwd"].dropna().median()), lat_median=float(x[f"{m}_lat"].dropna().median())) if len(e) else dict(n=0)
    pos = {}
    for n in ("coda", "vox"):
        x = P[P.det == n]; pos[n] = {"all": {"fp": pst(x, "fp"), "hmr2": pst(x, "h")}}
        for bn, (lo, hi) in {"<5": (0, 5), "5-8": (5, 8), "8-12": (8, 12), "12+": (12, 1e3)}.items(): xs = x[(x.range_m >= lo) & (x.range_m < hi)]; pos[n][bn] = {"n": int(len(xs)), "fp": pst(xs, "fp"), "hmr2": pst(xs, "h")}
    pos["detector_centre_disagreement_median_m"] = float(P[P.det == "coda"].other_dist.median()); pos["detector_centre_disagreement_p90_m"] = float(P[P.det == "coda"].other_dist.quantile(.9)); pos["n_common_frames"] = int((P.det == "coda").sum())
    summ.update(evidence_boxes=int(len(ev_all)), found=tot, found_by_range=by_rng, bev_detection_overlap=ovl, camera_supported=dict(coda=dict(supported=sup["coda"][0], in_fov_15m=sup["coda"][1]), vox=dict(supported=sup["vox"][0], in_fov_15m=sup["vox"][1])), tracks=trk, camera_person_continuity=cont, positions=pos)
    (REP / f"summary_thr{thr}.json").write_text(json.dumps(summ, indent=1)); print(json.dumps({k: v for k, v in summ.items() if k != "windows"}, indent=1)); return ev_all




def examples(thr=0.3, per_kind=3):
    """rendered frames where exactly one detector paired with a confident, tall YOLO person box (reports/cam_lidar/coda/only_<det>_<k>.jpg)."""
    import cv2
    from .match_video import load_images
    from .calib_k import backproject
    cal = A.calibration_refit(); cal3 = mc._lidar_cal(); rng = np.random.default_rng(3); picks = []
    wd = {rec: load_window(rec, thr) for rec, _ in WINDOWS}
    for kind in ("coda", "vox"):
        pool = []
        for rec, w in wd.items():
            ev = w["ev"]; fc, fv = set(w["p_coda"].cam_row), set(w["p_vox"].cam_row); fk, fo = (fc, fv) if kind == "coda" else (fv, fc)
            c = ev[ev.cam_row.isin(fk) & ~ev.cam_row.isin(fo) & (ev.conf >= 0.7) & ((ev.y1 - ev.y0) >= 150)]
            pool += [(rec, int(r.cam_row)) for r in c.itertuples()]
        sel = [pool[i] for i in rng.permutation(len(pool))[:per_kind]] if pool else []; picks += [(kind, rec, cr) for rec, cr in sel]
    full = {"coda": {rec: pd.concat([coda_dets(rec, t0)]) for rec, t0 in WINDOWS}, "vox": {rec: vox_dets(rec, t0) for rec, t0 in WINDOWS}}
    for n, (kind, rec, cr) in enumerate(picks):
        w = wd[rec]; c = w["ev"][w["ev"].cam_row == cr].iloc[0]; tq = int(c.t_ns); imgs = load_images(rec, tq - 1_000_000, tq + 1_000_000)
        if not imgs: continue
        im = cv2.imdecode(list(imgs.values())[0], 1); fx, fy = (np.array(a).ravel()[0] for a in backproject(cal3, np.array([c.foot_u]), np.array([c.foot_v])))
        txt = []
        for name, col in (("vox", (255, 255, 0)), ("coda", (255, 0, 255))):
            d = w[name]; sc = d[(d.t_ns - tq).abs() <= 50e6]; sc = sc[(sc.t_ns - tq).abs() == (sc.t_ns - tq).abs().min()] if len(sc) else sc
            for r in sc.itertuples():
                xr, yr = A.to_robot(rec, int(r.t_ns), np.array([r.ox]), np.array([r.oy])); pb = proj_box(cal, float(xr[0]), float(yr[0]))
                if pb: cv2.rectangle(im, (int(pb[0]), int(pb[1])), (int(pb[2]), int(pb[3])), col, 1)
            p = w["p_" + name]; q = p[p.cam_row == cr]
            if len(q):
                r = d.loc[int(q.det_idx.iloc[0])]; xr, yr = A.to_robot(rec, int(r.t_ns), np.array([r.ox]), np.array([r.oy])); pb = proj_box(cal, float(xr[0]), float(yr[0]))
                if pb: cv2.rectangle(im, (int(pb[0]), int(pb[1])), (int(pb[2]), int(pb[3])), col, 5)
                txt.append(f"{name}: found (score {r.score:.2f})")
            elif np.isfinite(fx):   # nearest same-detector candidate of ANY score near the person's foot point
                ff = full[name][rec]; ff = ff[(ff.t_ns - tq).abs() <= 50e6]; ff = ff[(ff.t_ns - tq).abs() == (ff.t_ns - tq).abs().min()] if len(ff) else ff
                if len(ff):
                    xr, yr = A.to_robot(rec, int(ff.t_ns.iloc[0]), ff.ox.values, ff.oy.values); dd = np.hypot(xr - fx, yr - fy); j = int(np.argmin(dd)); txt.append(f"{name}: missed; nearest candidate {dd[j]:.1f} m away, score {float(ff.score.iloc[j]):.2f}")
        cv2.rectangle(im, (int(c.x0), int(c.y0)), (int(c.x1), int(c.y1)), (255, 255, 255), 3)
        cv2.putText(im, f"rec{rec}  only {'CODa-16 PV-RCNN' if kind == 'coda' else 'VoxelNeXt'} finds this person (YOLO conf {c.conf:.2f})", (10, 36), 0, 1.0, (0, 255, 255), 3)
        for i, t in enumerate(txt): cv2.putText(im, t, (10, 76 + 38 * i), 0, 0.9, (0, 255, 255), 2)
        cv2.putText(im, "white = YOLO person; cyan = VoxelNeXt, magenta = CODa-16 (thin = other detections >= 0.3, thick = the paired one)", (10, 700), 0, 0.7, (255, 255, 255), 2)
        cv2.imwrite(str(REP / f"only_{kind}_{n % per_kind}.jpg"), cv2.resize(im, (960, 540)))
    print("examples", len(picks))


if __name__ == "__main__":
    {"prep": prep, "report": lambda: [report(0.3), report(0.5)], "examples": examples}[sys.argv[1]]()
