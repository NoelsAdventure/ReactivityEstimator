"""Review video for STARS person <-> SCAND track matches (one 20-row episode per clip).

Left: bird's-eye in the robot frame at each row's time. White = released STARS person (trail + current dot), green = matched
camera track, orange = matched lidar track, grey dots = other lidar boxes (score >= 0.3), wedge = approximate camera FOV.
Right: the bag camera frame nearest the row time with the matched camera box in green and other camera boxes in grey.
Header: episode, person, released label, status and the numbers behind it. Samples are stratified for display only
(more non-not_consider labels than the dataset has); no threshold is chosen from this video.

Usage: python -m scand_hst.match_video [--seed 0] [--verified 8] [--probable 3] [--ambiguous 3] [--lidar 2]
"""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import match_core as mc
from .associate import encode_video
from .bag_inventory import BAG_DIR, recording_number
from .bev_video import RANGE, P, base_panel, color, to_robot, px
from .stars_align_all import OUT

REP = Path(__file__).resolve().parents[3] / "scand-hst/reports"
HALF_FOV = np.deg2rad(45)


def pick(df, n, rng, rare_first=True):
    if n == 0 or len(df) == 0:
        return df.iloc[:0]
    rare = df[df.label != "not_consider"]
    take = rare.sample(min(len(rare), n // 2 + n % 2), random_state=int(rng.integers(1 << 30))) if rare_first else rare.iloc[:0]
    rest = df.drop(take.index)
    take = pd.concat([take, rest.sample(min(len(rest), n - len(take)), random_state=int(rng.integers(1 << 30)))])
    return take.drop_duplicates(["recording"]).head(n) if len(take) > n else take


def load_images(rec, t0, t1):
    from rosbags.highlevel import AnyReader

    bag = next(p for p in BAG_DIR.glob("*.bag") if recording_number(p) == rec)
    out = {}
    with AnyReader([bag]) as r:
        conns = [c for c in r.connections if c.topic == "/image_raw/compressed"]
        for c, t, raw in r.messages(connections=conns, start=int(t0), stop=int(t1)):
            out[int(t)] = np.frombuffer(bytes(r.deserialize(raw, c.msgtype).data), np.uint8)
    return out


def render(sample, al, tmp):
    rec, ep_name, pid = int(sample.recording), sample.episode, sample.person
    e = al[al.episode == ep_name].iloc[0]
    tq = np.array(json.loads(e.row_t_ns), np.int64)
    ep = json.loads((mc.BULK.parents[1] / "stars_release/dataset_split" / e.split / "ssub" / e.scene / f"episode_{ep_name.rsplit('_', 1)[1]}.json").read_text())
    a = np.array(ep["people_trajectories"][pid], float)
    keep = ~((np.abs(a[:, 1]) < 1e-9) & (np.abs(a[:, 2]) < 1e-9))
    pq = mc.stars_to_odom(rec, int(e.start_odom_idx), a[:, 1:3])
    cam = pd.read_parquet(mc.BULK / f"rec{rec}/camera_people.parquet")
    lid = pd.read_parquet(mc.BULK / f"rec{rec}/lidar_tracks.parquet")
    ctr = mc.tracks(rec, "camera").get(sample.camera_assigned) if pd.notna(sample.camera_assigned) else None
    ltr = mc.tracks(rec, "lidar").get(sample.lidar_assigned) if pd.notna(sample.lidar_assigned) else None
    imgs = load_images(rec, tq.min() - 3e8, tq.max() + 3e8)
    it = np.array(sorted(imgs))
    ct = np.sort(cam.t_ns.unique())
    scan_t = np.sort(lid.t_ns.unique())
    paths = []
    for i, t in enumerate(tq):
        pose = mc.pose_at(rec, float(t))
        A = base_panel(f"{ep_name}  p{pid}  row {i + 1}/20")
        for sg in (-1, 1):
            cv2.line(A, px(0, 0), px(RANGE * np.cos(HALF_FOV), sg * RANGE * np.sin(HALF_FOV)), (90, 90, 40), 1)
        j = scan_t[np.argmin(np.abs(scan_t - t))]
        for r in lid[lid.t_ns == j].itertuples():
            if abs(j - t) < 2e8:
                x, y = to_robot(r.ox, r.oy, pose)
                cv2.circle(A, px(x, y), 3, (110, 110, 110), -1)

        def trail(tr, col, upto=t, radius=7):
            if tr is None:
                return
            tt, xy = tr
            m = tt <= upto
            if not m.any():
                return
            pts = np.array([px(*to_robot(x, y, pose)) for x, y in xy[m][-40:]])
            if len(pts) > 1:
                cv2.polylines(A, [pts], False, tuple(int(c * 0.6) for c in col), 2)
            if abs(tt[m][-1] - t) < 3e8:
                cv2.circle(A, tuple(pts[-1]), radius, col, -1)

        trail(ltr, (60, 150, 255), radius=6)
        trail(ctr, (60, 220, 90))
        ptr = (tq[keep], pq[keep])
        trail(ptr, (255, 255, 255), radius=5)
        top = np.full((P, 960, 3), 20, np.uint8)
        if len(it):
            ti = int(it[np.argmin(np.abs(it - t))])
            im = cv2.imdecode(imgs[ti], cv2.IMREAD_COLOR)
            sc = 960 / im.shape[1]
            im = cv2.resize(im, (960, int(im.shape[0] * sc)))
            k = int(ct[np.argmin(np.abs(ct - ti))])
            for r in cam[cam.t_ns == k].itertuples():
                if abs(k - ti) > 7e7:
                    continue
                hit = pd.notna(sample.camera_assigned) and r.track == sample.camera_assigned
                col = (60, 220, 90) if hit else (140, 140, 140)
                b = [int(v * sc) for v in (r.x0, r.y0, r.x1, r.y1)]
                cv2.rectangle(im, (b[0], b[1]), (b[2], b[3]), col, 3 if hit else 1)
                if hit:
                    cue = f"head {np.degrees(r.head_yaw_camera):+.0f}" if r.head_valid else ("body %+.0f" % np.degrees(r.body_yaw_camera) if r.body_valid else "no pose cue")
                    cv2.putText(im, f"track {r.track}  {cue}", (b[0], max(b[1] - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
            top[:im.shape[0]] = im
        hdr = np.full((70, P + 960, 3), 12, np.uint8)
        txt = [f"STARS {ep_name} person {pid}   released label: {sample.label}   status: {sample.status}",
               f"camera track {sample.camera_assigned} cost {sample.camera_cost:.2f} m margin {sample.camera_margin:.2f} | lidar track {sample.lidar_assigned} cost {sample.lidar_cost:.2f} | bearing agreement {sample.agree if pd.notna(sample.agree) else float('nan'):.2f}"]
        for q, line in enumerate(txt):
            cv2.putText(hdr, line, (8, 26 + 28 * q), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1)
        frame = np.vstack([hdr, np.hstack([A, top])])
        f = tmp / f"{ep_name}_{pid}_{i:02d}.png"
        cv2.imwrite(str(f), frame)
        paths.append(f)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verified", type=int, default=8)
    ap.add_argument("--probable", type=int, default=3)
    ap.add_argument("--ambiguous", type=int, default=3)
    ap.add_argument("--lidar", type=int, default=2)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    m = pd.read_parquet(OUT / "person_matches.parquet")
    al = pd.read_parquet(OUT / "episode_alignment.parquet")
    sel = pd.concat([pick(m[m.status == s], n, rng) for s, n in
                     (("verified", a.verified), ("probable", a.probable), ("ambiguous", a.ambiguous), ("lidar_candidate", a.lidar))])
    tmp = REP / "frames_match"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    paths = []
    for s in sel.itertuples():
        paths += render(s, al, tmp)
        print(s.episode, s.person, s.status, s.label, flush=True)
    encode_video(paths, REP / "match_review.mp4", hold=0.3)
    sel[["episode", "person", "split", "recording", "label", "status", "camera_assigned", "lidar_assigned", "camera_cost", "camera_margin", "agree"]].to_json(
        REP / "match_review_samples.json", orient="records", indent=1)
    print(len(sel), "samples,", len(paths), "frames")


if __name__ == "__main__":
    main()
