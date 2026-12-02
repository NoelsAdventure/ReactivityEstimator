"""Synchronised image / LiDAR overlays for the unified identities: camera boxes (solid, coloured by person_uid; white = no link) and the projected LiDAR person boxes at the same bag time (thicker dashed outline for
predicted rather than observed Kalman states), labelled with the original track ids. Frames are read from the bag by image-message index; calibration = the refit model of unify_calibration.json.
Usage: python -m scand_hst.unify_render --recording 74 [--video-seconds 10]"""
import argparse, hashlib
from pathlib import Path
import cv2, numpy as np, pandas as pd
from rosbags.highlevel import AnyReader
from .bag_inventory import BAG_DIR, recording_number
from . import unify_assoc as A

OUT = A.REP / "unify_overlays"


def color(uid):
    h = hashlib.md5(str(uid).encode()).digest(); return (int(60 + h[0] % 190), int(60 + h[1] % 190), int(60 + h[2] % 190))


def read_frames(rec, wanted):
    """wanted: set of image-message indices -> {idx: bgr image}."""
    bag = next(p for p in BAG_DIR.glob("*.bag") if recording_number(p) == rec); got = {}; mx = max(wanted); n = 0
    with AnyReader([bag]) as r:
        conns = [c for c in r.connections if c.topic == "/image_raw/compressed"]
        for c, t, raw in r.messages(connections=conns):
            if n in wanted:
                m = r.deserialize(raw, c.msgtype); got[n] = cv2.imdecode(np.frombuffer(bytes(m.data), np.uint8), cv2.IMREAD_COLOR)
            n += 1
            if n > mx: break
    return got


def draw(rec, img, cam_rows, ks_scan, cal, title):
    out = img.copy(); cal3 = tuple(cal[:3]); dx, dy = cal[3], cal[4]
    for r in cam_rows.itertuples():
        col = color(r.person_uid) if r.link_status == "linked" else (255, 255, 255); cv2.rectangle(out, (int(r.box_u0), int(r.box_v0)), (int(r.box_u1), int(r.box_v1)), col, 2)
        cv2.putText(out, f"c{r.orig_track}" + (f"->{r.person_uid.split('_')[-1]}" if r.link_status == "linked" else ""), (int(r.box_u0), max(14, int(r.box_v0) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    for r in ks_scan.itertuples():
        xc, yc = r.x_robot - dx, r.y_robot - dy
        if xc < 0.6: continue
        u0, v0, _ = A.project_pts(cal3, np.array([xc]), np.array([yc]), 0.0); u1, v1, _ = A.project_pts(cal3, np.array([xc]), np.array([yc]), 1.7); w = 0.3 * A.K["fx"] / xc
        if not (-50 < u0[0] < 1330): continue
        col = color(r.person_uid) if r.link_status == "linked" else (160, 160, 160); th = 2 if r.position_kind == "observed" else 1
        cv2.rectangle(out, (int(u0[0] - w), int(v1[0])), (int(u0[0] + w), int(v0[0])), col, th, cv2.LINE_AA)
        cv2.putText(out, f"L{r.orig_track}", (int(u0[0] - w), int(v0[0]) + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
    cv2.putText(out, title, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2); return out


def scenes(obs, cam_big_h=80):
    c = obs[(obs.source == "camera") & ((obs.box_v1 - obs.box_v0) >= cam_big_h)]; g = c.groupby("frame_or_scan"); n = g.size(); lk = g.link_status.apply(lambda s: (s == "linked").sum())
    rng = np.random.default_rng(0); pick = {}
    one = n[(n == 1) & (lk == 1)].index; pick["isolated person (one box, linked)"] = int(rng.choice(one)) if len(one) else None
    ov = {}
    for f, d in g:
        if len(d) < 2 or (d.link_status == "linked").sum() < 2: continue
        x0, x1 = d.box_u0.values, d.box_u1.values; i = np.minimum(x1[:, None], x1[None]) - np.maximum(x0[:, None], x0[None]); w = np.minimum((x1 - x0)[:, None], (x1 - x0)[None]); ov[f] = float(np.max(np.triu(i / np.maximum(w, 1), 1)))
    pick["crossing / overlapping boxes"] = int(max(ov, key=ov.get)) if ov else None
    crowd = n[(n >= 4) & (lk < n) & (lk >= 1)]; pick["crowded, some unmatched"] = int(crowd.sort_values().index[len(crowd) // 2]) if len(crowd) else None
    return pick


def render(rec, video_seconds=0):
    d = A.UNI / f"rec{rec}"; obs = pd.read_parquet(d / "observations.parquet"); cal = A.calibration_refit(); pick = scenes(obs); cam = obs[obs.source == "camera"]; lid = obs[obs.source == "lidar"]
    cam0 = pd.read_parquet(A.BULK / f"rec{rec}/camera_people.parquet"); fr2msg = cam0.groupby("frame").img_msg.first(); OUT.mkdir(exist_ok=True)
    want = {int(fr2msg[f]) for f in pick.values() if f is not None}; imgs = read_frames(rec, want); tiles = []
    scan_t = lid.groupby("frame_or_scan").t_ns.first(); tt = scan_t.values; sidx = scan_t.index.values
    for title, f in pick.items():
        if f is None: continue
        rows = cam[cam.frame_or_scan == f]; t = int(rows.t_ns.iloc[0]); j = max(np.searchsorted(tt, t, side="right") - 1, 0); ks_scan = lid[lid.frame_or_scan == sidx[j]]
        tiles.append(cv2.resize(draw(rec, imgs[int(fr2msg[f])], rows[(rows.box_v1 - rows.box_v0) >= 80], ks_scan, cal, f"rec {rec} | {title} | t={(t - cam.t_ns.min()) / 1e9:.1f}s"), (960, 540)))
    cv2.imwrite(str(OUT / f"rec{rec}_scenes.png"), np.vstack(tiles)); print("wrote", OUT / f"rec{rec}_scenes.png", list(pick.items()))
    if video_seconds and pick["crossing / overlapping boxes"] is not None:
        f0 = pick["crossing / overlapping boxes"]; frames = sorted(cam.frame_or_scan.unique()); sel = [f for f in frames if f0 - video_seconds * 5 <= f <= f0 + video_seconds * 5]; imgs = read_frames(rec, {int(fr2msg[f]) for f in sel})
        vw = cv2.VideoWriter(str(OUT / f"rec{rec}_crossing.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (960, 540))
        for f in sel:
            rows = cam[cam.frame_or_scan == f]; t = int(rows.t_ns.iloc[0]); j = max(np.searchsorted(tt, t, side="right") - 1, 0)
            vw.write(cv2.resize(draw(rec, imgs[int(fr2msg[f])], rows[(rows.box_v1 - rows.box_v0) >= 80], lid[lid.frame_or_scan == sidx[j]], cal, f"rec {rec} t={(t - cam.t_ns.min()) / 1e9:.1f}s"), (960, 540)))
        vw.release(); print("wrote", OUT / f"rec{rec}_crossing.mp4", len(sel), "frames")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--recording", type=int, required=True); ap.add_argument("--video-seconds", type=float, default=0); a = ap.parse_args(); render(a.recording, a.video_seconds)
