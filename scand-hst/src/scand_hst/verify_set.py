"""Build the blind human-verification set for STARS person <-> SCAND camera track matches.

Each item is one JPEG: 4 of the episode's 20 rows as a 2x2 grid. Every tile is the bag camera frame with the matched camera
box (green), other camera boxes (grey), where the released STARS position projects into the image (red cross, PHALP-compatible
camera model, so it sits slightly below the feet), and a small robot-frame inset (white dot = STARS person, green dot = matched
track). Status and costs are NOT drawn; they stay in reports/verify_key.json so the review is blind.

Mix (seeded): strong, verified-not-strong, probable, and decoys. A decoy shows a different person from the same episode (a
second-best track that is present at the same times and at least 1.5 m from the assigned track) in place of the match, so the
reviewer's catch rate on known-wrong items is measurable.

Usage: python -m scand_hst.verify_set [--seed 1] [--strong 25] [--verified 15] [--probable 10] [--decoy 10]
"""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import match_core as mc
from .bag_inventory import BAG_DIR, recording_number
from .calib_k import project
from .stars_align_all import OUT, STARS

REP = Path(__file__).resolve().parents[3] / "scand-hst/reports"
W, H = 640, 360


def load_images(rec, t0, t1):
    from rosbags.highlevel import AnyReader

    bag = next(p for p in BAG_DIR.glob("*.bag") if recording_number(p) == rec)
    out = {}
    with AnyReader([bag]) as r:
        conns = [c for c in r.connections if c.topic == "/image_raw/compressed"]
        for c, t, raw in r.messages(connections=conns, start=int(t0), stop=int(t1)):
            out[int(t)] = np.frombuffer(bytes(r.deserialize(raw, c.msgtype).data), np.uint8)
    return out


def pick_decoy(rec, assigned, cands, tq):
    """A track that is a different person: co-present with the assigned one on >= 3 rows and >= 1.5 m away there."""
    ta, xa = mc.tracks(rec, "camera")[assigned]
    for r in cands.itertuples():
        if r.track == assigned:
            continue
        tb, xb = mc.tracks(rec, "camera")[int(r.track)]
        d = []
        for t in tq:
            if np.abs(ta - t).min() < 0.08e9 and np.abs(tb - t).min() < 0.08e9:
                d.append(np.hypot(np.interp(t, ta, xa[:, 0]) - np.interp(t, tb, xb[:, 0]), np.interp(t, ta, xa[:, 1]) - np.interp(t, tb, xb[:, 1])))
        if len(d) >= 3 and np.median(d) >= 1.5:
            return int(r.track)
    return None


def tiles(rec, ep, pid, track, e, pq_odom, tq, rows_present, cam, imgs):
    it = np.array(sorted(imgs))
    ct = np.sort(cam.t_ns.unique())
    pick = np.linspace(0, len(rows_present) - 1, 4).round().astype(int)
    out = []
    for k in pick:
        i = rows_present[k]
        t = tq[i]
        ti = int(it[np.argmin(np.abs(it - t))])
        im = cv2.resize(cv2.imdecode(imgs[ti], cv2.IMREAD_COLOR), (W, H))
        sx, sy = W / 1280, H / 720
        c = int(ct[np.argmin(np.abs(ct - ti))])
        pos = None
        for r in cam[cam.t_ns == c].itertuples():
            if abs(c - ti) > 7e7:
                continue
            hit = r.track == track
            b = [int(v) for v in (r.x0 * sx, r.y0 * sy, r.x1 * sx, r.y1 * sy)]
            cv2.rectangle(im, (b[0], b[1]), (b[2], b[3]), (60, 220, 90) if hit else (150, 150, 150), 3 if hit else 1)
        xr, yr = mc._robot_frame(rec, np.array([t]), pq_odom[i:i + 1])
        red = (40, 40, 255)
        marks, avoid = [], []
        if xr[0] > 0.5:
            u, v = project(mc._phalp_cal(), xr, yr)
            cu, cv_ = float(u[0]) * sx, float(v[0]) * sy
            ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
            ru, rv = project(mc._phalp_cal(), xr[0] + 1.5 * np.cos(ang), yr[0] + 1.5 * np.sin(ang))
            ring = np.stack([ru * sx, rv * sy], 1)
            if 0 <= cu <= W and 0 <= cv_ <= H:
                marks.append(("cross", cu, cv_, ring))
                avoid.append((cu, cv_))
            else:
                marks.append(("off", cu, cv_, ring))
        else:
            marks.append(("behind", 0, 0, None))
        # robot-frame inset
        ins = np.full((150, 150, 3), 24, np.uint8)
        s = 6.0
        cv2.circle(ins, (75, 140), int(5 * s), (60, 60, 60), 1)
        for sg in (-1, 1):
            cv2.line(ins, (75, 140), (int(75 - 14 * s * np.sin(sg * 0.78)), int(140 - 14 * s * np.cos(sg * 0.78))), (90, 90, 40), 1)
        tt, xy = mc.tracks(rec, "camera")[track]
        if np.abs(tt - t).min() < 0.1e9:
            gx, gy = mc._robot_frame(rec, np.array([t]), np.array([[np.interp(t, tt, xy[:, 0]), np.interp(t, tt, xy[:, 1])]]))
            cv2.circle(ins, (int(75 - gy[0] * s), int(140 - gx[0] * s)), 6, (60, 220, 90), -1)
        cv2.circle(ins, (int(75 - yr[0] * s), int(140 - xr[0] * s)), 5, (255, 255, 255), -1)
        cv2.fillPoly(ins, [np.array([[75, 132], [71, 142], [79, 142]])], (200, 200, 200))
        # box centre also counts as something not to cover
        for r in cam[cam.t_ns == c].itertuples():
            if r.track == track and abs(c - ti) <= 7e7:
                avoid.append(((r.x0 + r.x1) / 2 * sx, (r.y0 + r.y1) / 2 * sy))
        corners = {"bl": (6, H - 156), "br": (W - 156, H - 156), "tl": (6, 36), "tr": (W - 156, 36)}
        def clearance(o):
            x0_, y0_ = o
            return min([np.hypot(max(x0_ - x, 0, x - (x0_ + 150)), max(y0_ - y, 0, y - (y0_ + 150))) for x, y in avoid] or [1e9])
        ox, oy = max(corners.values(), key=clearance)
        roi = im[oy:oy + 150, ox:ox + 150]
        im[oy:oy + 150, ox:ox + 150] = cv2.addWeighted(roi, 0.25, ins, 0.75, 0)
        cv2.rectangle(im, (ox, oy), (ox + 150, oy + 150), (120, 120, 120), 1)
        for kind_, cu, cv_, ring in marks:  # drawn last so nothing covers them
            if ring is not None:
                for q in range(0, len(ring), 2):
                    cv2.line(im, tuple(ring[q].astype(int)), tuple(ring[(q + 1) % len(ring)].astype(int)), red, 1)
            if kind_ == "cross":
                cv2.drawMarker(im, (int(cu), int(cv_)), red, cv2.MARKER_TILTED_CROSS, 26, 3)
                cv2.putText(im, "STARS", (int(cu) + 12, int(cv_) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, red, 2)
            elif kind_ == "off":
                ex, ey = int(np.clip(cu, 14, W - 14)), int(np.clip(cv_, 40, H - 14))
                where = "below the frame (very close)" if cv_ > H else "left of the frame" if cu < 0 else "right of the frame" if cu > W else "above the frame"
                cv2.circle(im, (ex, ey), 9, red, -1)
                cv2.putText(im, "STARS " + where, (max(8, min(ex - 90, W - 280)), max(24, ey - 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, red, 2)
            else:
                cv2.putText(im, "STARS: behind or beside the robot", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, red, 2)
        cv2.putText(im, f"row {i + 1}/20", (W - 110, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        out.append(im)
    return np.vstack([np.hstack(out[:2]), np.hstack(out[2:])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--strong", type=int, default=25)
    ap.add_argument("--verified", type=int, default=15)
    ap.add_argument("--probable", type=int, default=10)
    ap.add_argument("--decoy", type=int, default=10)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    m = pd.read_parquet(OUT / "person_matches.parquet")
    al = pd.read_parquet(OUT / "episode_alignment.parquet").set_index("episode")
    pf = pd.read_parquet(OUT / "person_frame_alignment.parquet")
    strong = m[m.strong.fillna(False).astype(bool)]
    verified = m[(m.status == "verified") & ~m.strong.fillna(False).astype(bool)]
    probable = m[m.status == "probable"]

    def draw(df, n, used):
        df = df[~df.set_index(["episode", "person"]).index.isin(used)]
        out = []
        for _, r in df.sample(frac=1, random_state=int(rng.integers(1 << 30))).iterrows():
            if sum(1 for o in out if o.recording == r.recording) < 2:
                out.append(r)
            if len(out) == n:
                break
        return out

    items, used = [], set()
    for kind, df, n in (("strong", strong, a.strong), ("verified", verified, a.verified), ("probable", probable, a.probable)):
        for r in draw(df, n, used):
            items.append((kind, r))
            used.add((r.episode, r.person))
    for r in draw(strong, a.decoy * 3, used)[: a.decoy * 3]:  # extra candidates; some have no usable decoy
        items.append(("decoy?", r))
        used.add((r.episode, r.person))

    tmp = REP / "verify"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    key, n_decoy = [], 0
    for kind, r in items:
        rec = int(r.recording)
        e = al.loc[r.episode]
        tq = np.array(json.loads(e.row_t_ns), np.int64)
        ep = json.loads((STARS / e.split / "ssub" / e.scene / f"episode_{r.episode.rsplit('_', 1)[1]}.json").read_text())
        arr = np.array(ep["people_trajectories"][r.person], float)
        pq = mc.stars_to_odom(rec, int(e.start_odom_idx), arr[:, 1:3])
        track = int(r.camera_assigned)
        if kind == "decoy?":
            if n_decoy >= a.decoy:
                continue
            keep = ~((np.abs(arr[:, 1]) < 1e-9) & (np.abs(arr[:, 2]) < 1e-9))
            c = mc.score(rec, "camera", tq[keep], pq[keep])
            d = pick_decoy(rec, track, c, tq)
            if d is None:
                continue
            track, kind = d, "decoy"
            n_decoy += 1
        tr = mc.tracks(rec, "camera")[track]
        present = [i for i, t in enumerate(tq) if np.abs(tr[0] - t).min() < 0.07e9]
        if len(present) < 4:
            continue
        cam = pd.read_parquet(mc.BULK / f"rec{rec}/camera_people.parquet")
        imgs = load_images(rec, tq.min() - 3e8, tq.max() + 3e8)
        img = tiles(rec, r.episode, r.person, track, e, pq, tq, present, cam, imgs)
        iid = f"{r.episode}__{r.person}"
        cv2.imwrite(str(tmp / f"{iid}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        key.append({"id": iid, "episode": r.episode, "person": r.person, "kind": kind, "shown_track": track, "assigned_track": int(r.camera_assigned),
                    "label": r.label, "status": r.status, "strong": bool(r.strong), "recording": rec})
        print(len(key), iid, kind, flush=True)
    order = rng.permutation(len(key))
    key = [key[i] for i in order]
    (REP / "verify_key.json").write_text(json.dumps(key, indent=1))
    print(pd.DataFrame(key).kind.value_counts().to_dict())


if __name__ == "__main__":
    main()
