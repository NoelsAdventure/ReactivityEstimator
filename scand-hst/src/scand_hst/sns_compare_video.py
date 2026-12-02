"""Video: the SAME survey person seen three ways at the same moments of a SocialNav-SUB clip.
  white   the survey's own camera trajectory (SNS-native, PHALP positions; box in white on the image)
  green   OUR camera trajectory (YOLO12m + ByteTrack foot point through the lidar-fitted ground-plane model; box in green)
  orange  the matched SCAND LiDAR track (VoxelNeXt, linked by the matcher or the survey-box rule; projected person-sized box in orange)
  magenta (optional) the cone pairing: LiDAR points inside the camera box's viewing cone (cluster centroid)
Left: bird's-eye view in the robot frame at each step's own time (x forward = up), robot at the centre, grey dots = other LiDAR boxes, trails up to the current step. Right: the bag camera frame at that time.
Header: pairwise distances between the three positions at that step. Samples (from the 202 fused survey people): the largest camera-vs-LiDAR gaps, the largest survey-vs-ours gaps, and typical cases. Nothing here is a label.
Usage: python -m scand_hst.sns_compare_video [--n-gap 3 --n-sns 3 --n-typical 3]  -> reports/sns_traj_compare.mp4"""
import argparse, json, shutil
import cv2, numpy as np, pandas as pd
from . import match_core as mc
from . import unify_assoc as A
from .associate import encode_video
from .bev_video import RANGE, P, base_panel, px, to_robot
from .fuse_tracks import camera_xy_odom
from .unify_review_set import proj_box
from .match_video import load_images, HALF_FOV
from .calib_k import K  # noqa: F401

WS = A.REP.parents[1]; B = WS / "datasets/scand_stars_aligned"; REP = A.REP; SNS_FEAT = B / "v0_pilot/sns_all/features"
W_, G_, O_, M_ = (255, 255, 255), (60, 220, 90), (60, 150, 255), (220, 60, 220)


def cohort():
    """(clip, person) -> dict(recording, cam_track, lidar_track) for the fused survey people (matcher links plus survey-box links), as in native_all_fused.py."""
    d0 = pd.read_json(WS / "scand-hst/reports/match_validation_sns_rows.json"); d0["person"] = d0.person.astype(int)
    def st(r):
        if pd.notna(r.camera_assigned) and r.camera_cost <= 3.0 and pd.notna(r.agree):
            if r.camera_margin >= 0.3 and r.agree >= 0.7: return "verified"
            if r.agree >= 0.5: return "probable"
        return "other"
    d0["status"] = d0.apply(st, axis=1); m0 = d0[d0.status.isin(["verified", "probable"]) & d0.lidar_assigned.notna()].copy(); m0["lid"] = m0.lidar_assigned; m0["cam"] = m0.camera_assigned
    bl = pd.read_csv(B / "v1_stage2b/stage2b/sns_box_link.csv"); bl = bl[(bl.agree_box >= 0.7) & ((bl.second_agree < 0.5) | (bl.agree_box - bl.second_agree >= 0.2))]
    m1 = d0.merge(bl[["clip", "person", "lidar_box"]], on=["clip", "person"]); m1 = m1[~m1.status.isin(["verified", "probable"])].copy(); m1["lid"] = m1.lidar_box; m1["cam"] = m1.truth
    allp = pd.concat([m0[["clip", "person", "lid", "cam"]], m1[["clip", "person", "lid", "cam"]]]); return {(r.clip, int(r.person)): (int(r.lid), int(r.cam)) for r in allp.itertuples()}


def sns_clip(clip):
    """Robot poses [10,3] and people {label id: [10,3]} of a survey clip, in the robot frame of step 0 (same reading as stage2/sns_verify_eval.clip_arrays)."""
    L = json.loads((WS / f"datasets/socialnav_sub/data/prompts/{clip}/{clip}_localized_obj_coords.json").read_text()); lab = L["tracking_id_to_annotated_label_id"]; tr = L["track_id_to_object_trajectory"]; people = {}
    for tid, lid in sorted(lab.items(), key=lambda kv: kv[1]):
        arr = np.full((10, 3), np.nan, np.float32)
        for d_ in tr[tid]: arr[d_["timestep"]] = [float(d_["center_x"]), float(d_["center_y"]), float(d_["yaw"])]
        people[lid] = arr
    return None, people


def gather(clip, person, lid, cam_trk, cone):
    rec = int(clip.split("_")[0]); rw = pd.read_parquet(B / f"v0_pilot/sns_all/rows/{clip}.parquet"); tq = np.sort(rw.bag_ns.unique()).astype(np.int64)
    robot, people = sns_clip(clip); p_sns = people[person]; x0, y0, a0 = mc.pose_at(rec, float(tq[0])); c0, s0 = np.cos(a0), np.sin(a0)
    sns_odom = np.stack([x0 + c0 * p_sns[:, 0] - s0 * p_sns[:, 1], y0 + s0 * p_sns[:, 0] + c0 * p_sns[:, 1]], 1)
    tc, xc = camera_xy_odom(rec, cam_trk); tl, xl = mc.tracks(rec, "lidar")[lid]
    cam_pts = np.full((10, 2), np.nan); lid_pts = np.full((10, 2), np.nan)
    for s, t in enumerate(tq):
        if len(tc):
            j = int(np.argmin(np.abs(tc - t)))
            if abs(tc[j] - t) <= 0.1e9: cam_pts[s] = xc[j]
        if len(tl):
            j = np.searchsorted(tl, t); jj = np.clip([j - 1, j], 0, len(tl) - 1); k = jj[int(np.argmin(np.abs(tl[jj] - t)))]
            if abs(tl[k] - t) <= 0.25e9: lid_pts[s] = [np.interp(t, tl, xl[:, 0]), np.interp(t, tl, xl[:, 1])]
    cone_pts = np.full((10, 2), np.nan)
    for r in cone[(cone["clip"] == clip) & (cone.person == person)].itertuples():
        x, y, a = mc.pose_at(rec, float(r.t_ns)); cone_pts[int(r.step)] = [x + np.cos(a) * r.x - np.sin(a) * r.y, y + np.sin(a) * r.x + np.cos(a) * r.y]
    return rec, tq, sns_odom, cam_pts, lid_pts, cone_pts


def gaps(sns, cam, lid):
    d = lambda a, b: np.nanmedian(np.hypot(*(a - b).T)) if np.isfinite(a[:, 0] * b[:, 0]).sum() >= 3 else np.nan
    return d(cam, lid), d(sns, cam), d(sns, lid)


def render(clip, person, rec, tq, sns, cam, lid, cone, cal, tmp, title):
    cam_all = pd.read_parquet(mc.BULK / f"rec{rec}/camera_people.parquet"); lt = pd.read_parquet(mc.BULK / f"rec{rec}/lidar_tracks.parquet"); scan_t = np.sort(lt.t_ns.unique())
    imgs = load_images(rec, tq.min() - 3e8, tq.max() + 3e8); it = np.array(sorted(imgs)); feats = np.load(SNS_FEAT / f"{clip}.npz", allow_pickle=True); pidx = [str(x) for x in feats["person_ids"]].index(str(person)); paths = []
    for s, t in enumerate(tq):
        pose = mc.pose_at(rec, float(t)); Apan = base_panel(f"{clip}  person {person}  step {s + 1}/10")
        for sg in (-1, 1): cv2.line(Apan, px(0, 0), px(RANGE * np.cos(HALF_FOV), sg * RANGE * np.sin(HALF_FOV)), (90, 90, 40), 1)
        j = scan_t[np.argmin(np.abs(scan_t - t))]
        for r in lt[lt.t_ns == j].itertuples():
            if abs(j - t) < 2e8: x, y = to_robot(r.ox, r.oy, pose); cv2.circle(Apan, px(x, y), 3, (110, 110, 110), -1)
        def trail(pts, col, rad):
            ok = np.isfinite(pts[:s + 1, 0]);
            if not ok.any(): return None
            q = np.array([px(*to_robot(x, y, pose)) for x, y in pts[:s + 1][ok]])
            if len(q) > 1: cv2.polylines(Apan, [q], False, tuple(int(c * 0.6) for c in col), 2)
            if ok[-1]: cv2.circle(Apan, tuple(q[-1]), rad, col, -1)
            return to_robot(*pts[s], pose) if ok[-1] else None
        pl = trail(lid, O_, 7); pc = trail(cam, G_, 6); ps = trail(sns, W_, 5); pm = trail(cone, M_, 4)
        top = np.full((P, 960, 3), 20, np.uint8)
        if len(it):
            ti = int(it[np.argmin(np.abs(it - t))]); im = cv2.imdecode(imgs[ti], cv2.IMREAD_COLOR); sc = 960 / im.shape[1]; im = cv2.resize(im, (960, int(im.shape[0] * sc)))
            b = feats["box"][pidx, s]
            if np.isfinite(b).all(): cv2.rectangle(im, (int(b[0] * sc), int(b[1] * sc)), (int(b[2] * sc), int(b[3] * sc)), W_, 2)
            k = int(np.sort(cam_all.t_ns.unique())[np.argmin(np.abs(np.sort(cam_all.t_ns.unique()) - ti))])
            for r in cam_all[cam_all.t_ns == k].itertuples():
                if abs(k - ti) <= 7e7 and r.track == cam_track_of[(clip, person)]: cv2.rectangle(im, (int(r.x0 * sc), int(r.y0 * sc)), (int(r.x1 * sc), int(r.y1 * sc)), G_, 3)
            for pt, col in ((pl, O_), (pm, M_)):
                if pt is not None:
                    bb = proj_box(cal, pt[0], pt[1])
                    if bb: cv2.rectangle(im, (int(bb[0] * sc), int(bb[1] * sc)), (int(bb[2] * sc), int(bb[3] * sc)), col, 3)
            top[:im.shape[0]] = im
        dist = lambda a, b: "n/a" if a is None or b is None else f"{np.hypot(a[0] - b[0], a[1] - b[1]):.1f} m"
        hdr = np.full((98, P + 960, 3), 12, np.uint8)
        lines = [title, f"white = survey camera   green = our camera (YOLO)   orange = matched LiDAR track   magenta = cone LiDAR cluster", f"step {s + 1}:  our camera vs LiDAR {dist(pc, pl)}   |   survey vs LiDAR {dist(ps, pl)}   |   survey vs our camera {dist(ps, pc)}"]
        for q, line in enumerate(lines): cv2.putText(hdr, line, (8, 24 + 28 * q), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1)
        f = tmp / f"{clip}_{person}_{s:02d}.png"; cv2.imwrite(str(f), np.vstack([hdr, np.hstack([Apan, top])])); paths.append(f)
    return paths


cam_track_of = {}


def main(n_gap=3, n_sns=3, n_typ=3, seed=0):
    co = cohort(); cone = pd.read_parquet(B / "v1_stage2f/cone_pairs.parquet"); cone = cone[cone.found]; rows = []
    for (clip, person), (lid, cam) in co.items():
        try: rec, tq, sns, camp, lidp, conep = gather(clip, person, lid, cam, cone)
        except Exception as e: continue
        g = gaps(sns, camp, lidp)
        if np.isfinite(g).all(): rows.append({"clip": clip, "person": person, "lid": lid, "cam": cam, "cl": g[0], "sc": g[1], "sl": g[2], "pack": (rec, tq, sns, camp, lidp, conep)}); cam_track_of[(clip, person)] = cam
    df = pd.DataFrame(rows); print("people with all three trajectories:", len(df), "| median gaps (m): our camera vs LiDAR", round(float(df.cl.median()), 2), " survey vs LiDAR", round(float(df.sl.median()), 2), " survey vs our camera", round(float(df.sc.median()), 2))
    used = set(); chosen = []
    def take(sub, n, kind):
        for ix in sub.index:
            if len(chosen) >= 99 or sum(1 for _, k in chosen if k == kind) >= n: break
            if df.loc[ix, "clip"] in used: continue
            used.add(df.loc[ix, "clip"]); chosen.append((ix, kind))
    take(df.sort_values("cl", ascending=False), n_gap, "largest our-camera vs LiDAR gap"); take(df.sort_values("sc", ascending=False), n_sns, "largest survey vs our-camera gap")
    mid = (df.cl - df.cl.median()).abs().sort_values(); take(df.loc[mid.index], n_typ, "typical")
    cal = A.calibration_refit(); tmp = REP / "frames_sns_compare"; shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True); paths = []
    for ix, kind in chosen:
        r = df.loc[ix]; rec, tq, sns, camp, lidp, conep = r.pack
        title = f"{r['clip']} person {int(r['person'])}  [{kind}]   medians: cam-LiDAR {r['cl']:.1f} m, survey-LiDAR {r['sl']:.1f} m, survey-cam {r['sc']:.1f} m"
        paths += render(r["clip"], int(r["person"]), rec, tq, sns, camp, lidp, conep, cal, tmp, title); print("rendered", r["clip"], int(r["person"]), kind, flush=True)
    encode_video(paths, REP / "sns_traj_compare.mp4", hold=0.9); print("wrote", REP / "sns_traj_compare.mp4", len(chosen), "clips")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n-gap", type=int, default=3); ap.add_argument("--n-sns", type=int, default=3); ap.add_argument("--n-typical", type=int, default=3); a = ap.parse_args(); main(a.n_gap, a.n_sns, a.n_typical)
