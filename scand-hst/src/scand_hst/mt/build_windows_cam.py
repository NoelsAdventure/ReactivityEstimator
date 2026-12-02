"""CAMERA-ONLY variant of build_windows: 2 s obs + 4 s future windows from YOLO12m+ByteTrack camera people.

Positions: camera ground-plane projection (`ox`,`oy` in v1_bulk/rec*/camera_people.parquet: estimated extrinsics,
jittery, bias vs lidar 1.6-2.2 m), already in the fixed odom frame from the pipeline's robot pose at detection time.
No LiDAR, no fused tracks, no smoothing. Works for all 109 recordings (the unified table exists for only 100).

Differences from the LiDAR builder (see build_windows.py for the shared protocol):
  * rows: camera_people with position_valid (not truncated, range < 25 m); one row per track per camera frame (~10 Hz)
  * continuous segment = consecutive valid rows <= MAX_GAP_S apart (ByteTrack gaps and invalid ground points break it)
  * target eligibility: median det_conf over the window >= MIN_CONF (target selection only; neighbours need only the obs frames)
  * jitter-aware speed cap: displacement over 1 s <= MAX_SPEED_1S * 1 s (a 0.2 s cap would reject noise, not jumps)
  * identity = ByteTrack id (can switch); no link to lidar or person_uid is used
Run: PYTHONPATH=src python -m scand_hst.mt.build_windows_cam [--recs ...] [--out DIR]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scand_hst.mt.build_windows import DS, GRID, MAX_GAP_S, N_NB, NB_RADIUS, OBS_F, STRIDE_S, UNI, split_map

OUT_DEFAULT = DS / "v1_mt_cam"
MIN_CONF, MAX_SPEED_1S = 0.5, 3.0


def segs(t):
    brk = np.where(np.diff(t) > MAX_GAP_S)[0]
    return list(zip(np.r_[0, brk + 1], np.r_[brk, len(t) - 1]))


def build_rec(rec):
    d = pd.read_parquet(DS / "v1_bulk" / f"rec{rec}" / "camera_people.parquet")
    if len(d) == 0:  # no camera detections for this recording (9 recordings: 118-120, 133-138)
        return [], {"speed": 0, "conf": 0}
    c = d[d.position_valid & d.ox.notna()].rename(columns={"track": "orig_track", "conf": "det_conf", "ox": "xo", "oy": "yo"})
    c = c.sort_values(["orig_track", "t_ns"]).drop_duplicates(["orig_track", "t_ns"])
    S = []
    for tid, g in c.groupby("orig_track"):
        t = g.t_ns.to_numpy() * 1e-9
        for i0, i1 in segs(t):
            S.append(dict(track=int(tid), t=t[i0:i1 + 1], xy=g[["xo", "yo"]].to_numpy()[i0:i1 + 1], conf=g.det_conf.to_numpy()[i0:i1 + 1]))
    s_t0 = np.array([s["t"][0] for s in S]); s_t1 = np.array([s["t"][-1] for s in S]); s_tr = np.array([s["track"] for s in S])
    rows, rej = [], {"speed": 0, "conf": 0}

    def grid_xy(s, tg):
        return np.stack([np.interp(tg, s["t"], s["xy"][:, 0]), np.interp(tg, s["t"], s["xy"][:, 1])], 1)

    for s in S:
        dur = s["t"][-1] - s["t"][0]
        if dur < GRID[-1] or len(s["t"]) < 8:
            continue
        for k in range(int((dur - GRID[-1]) // STRIDE_S) + 1):
            t0 = s["t"][0] + k * STRIDE_S
            tg = t0 + GRID
            m = (s["t"] >= tg[0]) & (s["t"] <= tg[-1])
            if np.median(s["conf"][m]) < MIN_CONF:
                rej["conf"] += 1; continue
            tgt = grid_xy(s, tg)
            if (np.linalg.norm(tgt[5:] - tgt[:-5], axis=1) / 1.0).max() > MAX_SPEED_1S:
                rej["speed"] += 1; continue
            cand = np.where((s_t0 <= tg[0]) & (s_t1 >= tg[OBS_F - 1]) & (s_tr != s["track"]))[0]
            nbs = []
            for ci in cand:
                nxy = grid_xy(S[ci], tg[:OBS_F])
                dist = float(np.linalg.norm(nxy[-1] - tgt[OBS_F - 1]))
                if dist <= NB_RADIUS and (np.linalg.norm(nxy[5:] - nxy[:-5], axis=1)).max() <= MAX_SPEED_1S:
                    nbs.append((dist, S[ci]["track"], nxy))
            nbs.sort(key=lambda x: x[0])
            nb = np.full((N_NB, OBS_F, 2), np.nan, np.float32); nid = np.full(N_NB, -1, np.int64)
            for q, (_, tr, xy) in enumerate(nbs[:N_NB]):
                nb[q] = xy; nid[q] = tr
            rows.append((rec, s["track"], int(round(t0 * 1e9)), tgt.astype(np.float32), nb, nid))
    return rows, rej


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recs", type=int, nargs="*")
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    recs = a.recs or sorted(int(p.name[3:]) for p in UNI.glob("rec*"))
    smap = split_map(recs)
    L = {k: [] for k in ("rec", "track", "t0", "tgt", "nb", "nid", "sp")}
    rej_tot = {"speed": 0, "conf": 0}
    for r in recs:
        rows, rej = build_rec(r)
        for k in rej_tot: rej_tot[k] += rej[k]
        for (rec, tr, t0, tgt, nb, nid) in rows:
            for k, v in zip(L, (rec, tr, t0, tgt, nb, nid, smap[rec][0])): L[k].append(v)
        print(f"rec{r}: {len(rows)} windows ({smap[r][0]})", flush=True)
    np.savez_compressed(out / "windows.npz", rec=np.array(L["rec"]), track=np.array(L["track"]), t0_ns=np.array(L["t0"], np.int64),
                        split=np.array(L["sp"]), target=np.stack(L["tgt"]), nb_obs=np.stack(L["nb"]), nb_track=np.stack(L["nid"]))
    (out / "split_manifest.json").write_text(json.dumps({str(r): {"split": s, "source": src} for r, (s, src) in smap.items()}, indent=1))
    sp = np.array(L["sp"])
    cfg = dict(source="camera_only", MIN_CONF=MIN_CONF, MAX_SPEED_1S=MAX_SPEED_1S, MAX_GAP_S=MAX_GAP_S, STRIDE_S=STRIDE_S, windows=len(sp),
               rejected=rej_tot, by_split={s: int((sp == s).sum()) for s in ("train", "dev", "test")},
               tracks=len(set(zip(L["rec"], L["track"]))), recordings=len(set(L["rec"])))
    (out / "window_config.json").write_text(json.dumps(cfg, indent=1))
    print(cfg)


if __name__ == "__main__":
    main()
