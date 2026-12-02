"""Review video built from the recommended models, one SNS clip at a time (ten SNS steps per clip, 1 s per step).
Left top      camera frame: ViTDet-H person boxes (colour = track id, green outline = the SNS box of a surveyed person, white = SNS box).
Left bottom   skeletal keypoints of the surveyed people: HMR2.0b (red), BlazePose heavy (orange), ViTPose+ large (purple), on ViTDet-H boxes.
A  raw LiDAR (nearest scan) + the detectors' boxes (VoxelNeXt cyan, CODa-16 magenta, score >= 0.3) + the skeleton model's orientation: HMR2 body yaw (thick yellow arrow) and head yaw (thin white arrow) at each camera person.
B  SNS ground truth: the released positions (white circles, p<id>), the released yaw (= walking direction) and each person's earlier steps.
C  LiDAR tracked: past-only Kalman tracks over VoxelNeXt (coloured ids, 3 s trails; unify_lidar) and over CODa-16 (magenta squares, same tracker).
D  camera tracked: ViTDet-H boxes + HMR2.0b ground positions (+0.22 m forward correction) with IoU-tracker ids and trails.
All BEV panels: robot frame at the step's frame time (x forward = up, y left = left), robot at the bottom, rings every 3 m. Output reports/dataset_compare/bev_best_<clip>.mp4 per clip and one concatenation.
Usage: python -m scand_hst.bev_best_video CLIP [CLIP ...]"""
import colorsys, json, shutil, subprocess, sys
import cv2, numpy as np, pandas as pd
from rosbags.highlevel import AnyReader
from . import match_core as mc, unify_assoc as A
from .bag_inventory import BAG_DIR, recording_number
from .lidar_det import raw_cloud
from .lidar_det_compare import track
from .sns_det_refs import OUT as DET, DATA
from .sns_lidar_coverage import step_times, WJ
from .pose_common import OUTD, MAP, REPORTS
from .pose_figs import EDGES

OUT = REPORTS / "dataset_compare"; Pn = 360; S = 30.0; CX, CY = 180, 335; SC = 0.3
def px(x, y): return int(CX - y * S), int(CY - x * S)
def col(i): r, g, b = colorsys.hsv_to_rgb((i * 0.61803) % 1.0, 0.75, 1.0); return int(b * 255), int(g * 255), int(r * 255)
def to_robot(ox, oy, pose): x, y, a = pose; dx, dy = ox - x, oy - y; return np.cos(a) * dx + np.sin(a) * dy, -np.sin(a) * dx + np.cos(a) * dy


def base(title):
    im = np.full((Pn, Pn, 3), 26, np.uint8)
    for r in (3, 6, 9): cv2.circle(im, (CX, CY), int(r * S), (50, 50, 50), 1, cv2.LINE_AA); cv2.putText(im, f"{r}m", (CX + 3, CY - int(r * S) + 12), 0, 0.35, (95, 95, 95), 1)
    cv2.line(im, (CX, 0), (CX, Pn), (40, 40, 40), 1); cv2.fillPoly(im, [np.array([px(0.35, 0), px(-0.2, 0.22), px(-0.2, -0.22)])], (255, 255, 255)); cv2.putText(im, title, (6, 16), 0, 0.46, (255, 255, 255), 1, cv2.LINE_AA); return im


def infov(x, y): return x > 0.3 and abs(np.degrees(np.arctan2(y, x))) < 50 and np.hypot(x, y) < 12.5


def legend(im, lines):
    for i, (t, c) in enumerate(lines): cv2.putText(im, t, (6, Pn - 8 - 14 * (len(lines) - 1 - i)), 0, 0.36, c, 1, cv2.LINE_AA)


def arrow(im, x, y, ang, L, c, th):
    a, b = px(x, y), px(x + L * np.cos(ang), y + L * np.sin(ang)); cv2.arrowedLine(im, a, b, c, th, cv2.LINE_AA, tipLength=0.35)


def box_poly(x, y, dx, dy, yaw):
    c, s = np.cos(yaw), np.sin(yaw); h = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * 0.5 * np.array([dx, dy]); return np.array([px(x + c * u - s * v, y + s * u + c * v) for u, v in h])


def pose_kp(models):
    refs = pd.read_csv(DET / "refs_vitdet.csv"); idx = {(r.clip, r.tid, r.step): i for i, r in enumerate(refs.itertuples())}; out = {}
    for m, thr in models:
        z = np.load(OUTD / f"{m}_vitdet.npz", allow_pickle=True); ix = MAP[str(z["layout"])]; sc = np.nan_to_num(z["score"][:, ix], nan=0.0); out[m] = (z["kp2d"][:, ix], (sc >= thr) & np.isfinite(z["kp2d"][:, ix, 0]))
    return idx, out


WHITE, CYAN, ORANGE, YELLOW = (255, 255, 255), (255, 210, 60), (40, 150, 255), (40, 230, 255)   # BGR: ground truth, LiDAR, camera, facing direction
FWD_CORR = 0.22


def shadow(im, x, y, c, shape):
    u, v = px(x, y)
    if shape == "d": cv2.polylines(im, [np.array([[u, v - 8], [u + 8, v], [u, v + 8], [u - 8, v]], np.int32)], True, c, 2, cv2.LINE_AA)
    else: cv2.circle(im, (u, v), 6, c, 2, cv2.LINE_AA)


def legend_bar(w):
    bar = np.full((58, w, 3), 16, np.uint8); x = 10
    for kind, c, txt in (("o", WHITE, "ground truth (SNS)"), ("c", CYAN, "LiDAR (VoxelNeXt)"), ("d", ORANGE, "camera (ViTDet-H boxes + HMR2 skeleton)"), ("a", YELLOW, "facing direction (camera skeleton, panel D)")):
        if kind == "o": cv2.circle(bar, (x + 8, 17), 7, c, 2, cv2.LINE_AA)
        elif kind == "c": cv2.rectangle(bar, (x + 1, 10), (x + 15, 24), c, 2)
        elif kind == "d": cv2.polylines(bar, [np.array([[x + 8, 9], [x + 16, 17], [x + 8, 25], [x, 17]], np.int32)], True, c, 2, cv2.LINE_AA)
        else: cv2.arrowedLine(bar, (x, 17), (x + 18, 17), c, 2, cv2.LINE_AA, tipLength=0.4)
        cv2.putText(bar, txt, (x + 24, 22), 0, 0.5, (235, 235, 235), 1, cv2.LINE_AA); x += 24 + int(cv2.getTextSize(txt, 0, 0.5, 1)[0][0]) + 26
    cv2.putText(bar, "Panels A to D: top view from the robot (robot = white triangle, up = forward, rings every 3 m, grey lines = camera view). B: shadows = where LiDAR and camera put each surveyed person, small dots = other people they saw, white arrow = walking direction.", (10, 46), 0, 0.42, (170, 176, 188), 1, cv2.LINE_AA); return bar


def run(clip, pos, kpidx, kps, yawj, cod_all):
    rec = int(clip.split("_")[0]); w = {x["clip"]: x for x in json.loads(WJ.read_text())}[clip]; st = step_times()[clip]; P_ = pos[pos["clip"] == clip]
    cam = pd.read_parquet(OUT / f"best_cam_{clip}.parquet"); det = pd.read_parquet(A.BULK / f"rec{rec}/lidar_det.parquet"); kfs = pd.read_parquet(A.UNI / f"rec{rec}/lidar_kf_states.parquet"); kfs = kfs[kfs.confirmed_final.astype(bool)]
    scans = {}
    with AnyReader([next(p for p in BAG_DIR.glob("*.bag") if recording_number(p) == rec)]) as r:
        conns = [c for c in r.connections if c.topic == "/velodyne_points"]
        for c, t, raw in r.messages(connections=conns, start=w["t0"], stop=w["t1"]): scans[int(t)] = raw_cloud(r.deserialize(raw, c.msgtype))[:, :3]
    stt = np.array(sorted(scans)); paths = []
    for s, t in enumerate(st):
        t = int(t); pose = tuple(float(v) for v in mc.pose_at(rec, float(t))); ps = P_[P_.step == s]
        if not len(stt): continue
        ts = int(stt[np.argmin(np.abs(stt - t))]); pts = scans[ts]; pts = pts[np.hypot(pts[:, 0], pts[:, 1]) < 14]; trail = int(3e9)
        # --- top left: people boxes
        img = cv2.imread(str(DET / "bagframes" / clip / f"{s}.jpg")); sx = 640 / img.shape[1]; cb = cv2.resize(img, (640, 360)); cf = cam[cam.t_ns == t]
        for r in cf.itertuples(): cv2.rectangle(cb, (int(r.x0 * sx), int(r.y0 * sx)), (int(r.x1 * sx), int(r.y1 * sx)), ORANGE, 2)
        for r in ps.itertuples(): cv2.rectangle(cb, (int(r.x0 * sx) - 2, int(r.y0 * sx) - 2), (int(r.x1 * sx) + 2, int(r.y1 * sx) + 2), WHITE, 1); cv2.putText(cb, f"p{int(r.person)}", (int(r.x0 * sx) + 3, int(r.y1 * sx) - 5), 0, 0.55, WHITE, 2, cv2.LINE_AA)
        cv2.rectangle(cb, (0, 0), (640, 24), (20, 20, 20), -1); cv2.putText(cb, "People boxes (orange); white = surveyed person p#", (6, 17), 0, 0.5, WHITE, 1, cv2.LINE_AA)
        # --- bottom left: skeleton (HMR2) zoomed on the surveyed people
        if len(ps):
            ux0, uy0, ux1, uy1 = ps.x0.min(), ps.y0.min(), ps.x1.max(), ps.y1.max(); cw_, ch_ = (ux1 - ux0) * 1.5 + 80, (uy1 - uy0) * 1.5 + 60; ch_ = max(ch_, cw_ * 9 / 16); cw_ = ch_ * 16 / 9
            cx0 = min(max((ux0 + ux1) / 2 - cw_ / 2, 0), max(img.shape[1] - cw_, 0)); cy0 = min(max((uy0 + uy1) / 2 - ch_ / 2, 0), max(img.shape[0] - ch_, 0)); cw_, ch_ = min(cw_, img.shape[1]), min(ch_, img.shape[0])
        else: cx0, cy0, cw_, ch_ = 0, 0, img.shape[1], img.shape[0]
        cs = cv2.resize(img[int(cy0):int(cy0 + ch_), int(cx0):int(cx0 + cw_)], (640, 360)); fx, fy = 640 / cw_, 360 / ch_; cs = (cs * 0.65).astype(np.uint8)
        for r in ps.itertuples():
            i = kpidx.get((clip, int(r.tid), s))
            if i is None: continue
            kp, v = kps["hmr2_0b"]; k = (kp[i] - np.array([cx0, cy0])) * np.array([fx, fy])
            for a_, b_ in EDGES:
                if v[i][a_] and v[i][b_]: cv2.line(cs, tuple(int(q) for q in k[a_]), tuple(int(q) for q in k[b_]), ORANGE, 3, cv2.LINE_AA)
            for j in range(17):
                if v[i][j]: cv2.circle(cs, tuple(int(q) for q in k[j]), 3, WHITE, -1, cv2.LINE_AA)
        cv2.rectangle(cs, (0, 0), (640, 24), (20, 20, 20), -1); cv2.putText(cs, "Skeleton of the surveyed people (HMR2, zoomed)", (6, 17), 0, 0.5, WHITE, 1, cv2.LINE_AA)
        # --- A raw lidar + detector boxes + facing direction
        A_ = base("A  Raw LiDAR + LiDAR detections")
        zc = np.clip((pts[:, 2] - pts[:, 2].min()) / 2.5, 0, 1)
        for (x_, y_, _), z in zip(pts, zc):
            u, v = px(x_, y_)
            if 0 <= u < Pn and 0 <= v < Pn: A_[v, u] = (int(90 + 100 * z),) * 3
        for b in det[(det.t_ns == ts) & (det.score >= SC)].itertuples():
            if infov(b.bx, b.by): cv2.polylines(A_, [box_poly(b.bx, b.by, b.dx, b.dy, b.yaw_v)], True, CYAN, 2, cv2.LINE_AA)
        # --- B ground truth + shadows
        B_ = base("B  Ground truth (SNS) + LiDAR and camera shadows"); errs_l, errs_c = [], []; mat_l, mat_c = [], []; n_gt = 0
        for tid, g in P_.groupby("tid"):
            g = g.sort_values("step"); cur_r = g[g.step == s]
            if not len(cur_r): continue
            rr = cur_r.iloc[0]; pose_rel = (float(rr.rob_x), float(rr.rob_y), float(rr.rel_yaw))
            def rb(xc, yc): dx, dy = xc - pose_rel[0], yc - pose_rel[1]; return np.cos(pose_rel[2]) * dx + np.sin(pose_rel[2]) * dy, -np.sin(pose_rel[2]) * dx + np.cos(pose_rel[2]) * dy
            gx, gy = rb(rr.sns_x, rr.sns_y); u, v = px(gx, gy)
            if np.isfinite(rr.vox_x): lx, ly = rb(rr.vox_x, rr.vox_y); cv2.line(B_, px(lx, ly), (u, v), CYAN, 1, cv2.LINE_AA); shadow(B_, lx, ly, CYAN, "c"); errs_l.append(np.hypot(lx - gx, ly - gy)); mat_l.append((lx, ly))
            if np.isfinite(rr.hmr2_x): hx, hy = rb(rr.hmr2_x, rr.hmr2_y); hx += FWD_CORR; cv2.line(B_, px(hx, hy), (u, v), ORANGE, 1, cv2.LINE_AA); shadow(B_, hx, hy, ORANGE, "d"); errs_c.append(np.hypot(hx - gx, hy - gy)); mat_c.append((hx, hy))
            n_gt += 1; cv2.circle(B_, (u, v), 7, WHITE, 2, cv2.LINE_AA); cv2.putText(B_, f"p{int(rr.person)}", (u + 9, v - 7), 0, 0.5, WHITE, 1, cv2.LINE_AA); yw = yawj.get((clip, int(tid), s))
            if yw is not None: arrow(B_, gx, gy, yw - pose_rel[2], 0.8, WHITE, 1)
        # other detected people in view (no ground truth): faint dots
        o_l = [(b.bx, b.by) for b in det[(det.t_ns == ts) & (det.score >= SC)].itertuples() if infov(b.bx, b.by) and all(np.hypot(b.bx - a_, b.by - c_) > 0.35 for a_, c_ in mat_l)]
        o_c = [(r.rx, r.ry) for r in cf.itertuples() if infov(r.rx, r.ry) and all(np.hypot(r.rx - a_, r.ry - c_) > 0.6 for a_, c_ in mat_c)]
        for x_, y_ in o_l: cv2.circle(B_, px(x_, y_), 3, (130, 105, 30), -1, cv2.LINE_AA)
        for x_, y_ in o_c: cv2.circle(B_, px(x_, y_), 3, (20, 90, 150), -1, cv2.LINE_AA)
        # --- C lidar tracked
        C_ = base("C  LiDAR tracked (numbers = track ids)")
        h = kfs[(kfs.t_ns <= ts) & (kfs.t_ns >= ts - trail)]
        for tid, g in h.groupby("kf_track"):
            pr = np.array([to_robot(r.x_odom, r.y_odom, pose) for r in g.itertuples()]); pp = np.array([px(a_, b_) for a_, b_ in pr])
            if not infov(*pr[-1]): continue
            if len(pp) > 1: cv2.polylines(C_, [pp], False, (130, 105, 30), 1, cv2.LINE_AA)
            if g.t_ns.iloc[-1] == ts: cv2.circle(C_, tuple(pp[-1]), 5, CYAN, -1, cv2.LINE_AA); cv2.putText(C_, str(int(tid)), (pp[-1][0] + 6, pp[-1][1] - 3), 0, 0.38, CYAN, 1, cv2.LINE_AA)
        # --- D camera tracked
        D_ = base("D  Camera tracked + facing direction")
        hc2 = cam[(cam.t_ns <= t) & (cam.t_ns >= t - trail)]
        for tid, g in hc2.groupby("trk"):
            g = g.sort_values("t_ns"); pr = np.array([to_robot(r.ox, r.oy, pose) for r in g.itertuples()]); pp = np.array([px(a_, b_) for a_, b_ in pr])
            if len(pp) > 1: cv2.polylines(D_, [pp], False, (20, 90, 150), 1, cv2.LINE_AA)
            if (g.t_ns == t).any():
                cv2.circle(D_, tuple(pp[-1]), 6, ORANGE, -1, cv2.LINE_AA); cv2.putText(D_, str(int(tid)), (pp[-1][0] + 7, pp[-1][1] - 4), 0, 0.42, ORANGE, 1, cv2.LINE_AA); lr = g[g.t_ns == t].iloc[-1]
                if infov(lr.rx, lr.ry): arrow(D_, lr.rx, lr.ry, lr.body_yaw, 1.0, YELLOW, 2)
        for im_ in (A_, B_, C_, D_):
            for sg in (-1, 1): cv2.line(im_, px(0, 0), px(12.5 * np.cos(np.deg2rad(50)), sg * 12.5 * np.sin(np.deg2rad(50))), (80, 80, 40), 1)
        right = np.vstack([np.hstack([A_, B_]), np.hstack([C_, D_])]); left = np.vstack([cb, cs]); head = np.full((34, 1360, 3), 14, np.uint8); x_ = 10
        for txt, c_ in ((f"{clip}   step {s + 1} of 10   |", WHITE), (f"surveyed people {n_gt}:", WHITE), (f"LiDAR found {len(mat_l)}", CYAN), (f"camera found {len(mat_c)}", ORANGE), ("|  others seen (dots in B):", (170, 170, 170)), (f"LiDAR {len(o_l)}", CYAN), (f"camera {len(o_c)}", ORANGE), ("|  median error:", (170, 170, 170)), (f"LiDAR {np.median(errs_l):.2f} m" if errs_l else "LiDAR -", CYAN), (f"camera {np.median(errs_c):.2f} m" if errs_c else "camera -", ORANGE)):
            cv2.putText(head, txt, (x_, 23), 0, 0.46, c_, 1, cv2.LINE_AA); x_ += int(cv2.getTextSize(txt, 0, 0.46, 1)[0][0]) + 10
        p = OUT / f"frames_bev_best/{clip}_{s}.png"; p.parent.mkdir(exist_ok=True); cv2.imwrite(str(p), np.vstack([head, np.hstack([left, right]), legend_bar(1360)])); paths.append(p)
    return paths


if __name__ == "__main__":
    import imageio_ffmpeg
    shutil.rmtree(OUT / "frames_bev_best", ignore_errors=True); pos = pd.read_csv(OUT / "positions_all.csv"); kpidx, kps = pose_kp((("hmr2_0b", 0.0),)); cod_all = pd.read_parquet(REPORTS / "cam_lidar/coda/coda16_sns_clips.parquet"); yawj = {}
    for d_ in sorted((DATA / "prompts").iterdir()):
        f = d_ / f"{d_.name}_localized_obj_coords.json"
        if f.exists():
            for tid, tr in json.loads(f.read_text())["track_id_to_object_trajectory"].items():
                for e in tr: yawj[(d_.name, int(tid), int(e["timestep"]))] = float(e["yaw"])
    paths = []
    for clip in sys.argv[1:]: paths += run(clip, pos, kpidx, kps, yawj, cod_all)
    lst = OUT / "frames_bev_best/list.txt"; lst.write_text("".join(f"file '{p}'\nduration 1.0\n" for p in paths))
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-vf", "fps=10,scale=1360:-2,format=yuv420p", "-c:v", "libx264", "-crf", "29", "-preset", "slow", str(OUT / "bev_best.mp4")], check=True); print(len(paths), "frames")
