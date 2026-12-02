"""Build trajectory-only 2 s obs + 4 s future windows (5 fps) from SCAND LiDAR Kalman tracks.

Protocol (matches the Multi-Transmotion checkpoints: 10 obs + 20 pred frames at 5 fps):
  * source: v1_unified/rec*/lidar_kf_states.parquet, odom frame (metres), robot motion excluded by construction
  * only source == 'observed' rows are measurements; Kalman-coasted rows are never used
  * target tracks: confirmed_final; the 30 grid points (0.2 s) must lie in ONE continuous observed segment
    (consecutive observed rows <= MAX_GAP_S apart; linear interpolation inside, never extrapolation)
  * windows at STRIDE_S stride inside a segment; windows with speed > MAX_SPEED (jumps / id switches) dropped
  * neighbours: any other track whose OBSERVED segment covers the whole obs interval, confirmed_at_time at the
    last obs row, within NB_RADIUS of the target at the last obs frame; nearest N_NB kept. Neighbours contribute
    observation frames only (no future).
  * split by recording BEFORE windowing: reuse v1_stage2/episodes.parquet controlled_split; recordings absent there
    get a deterministic sha256 bucket (15% test, 15% dev, 70% train).

Run: PYTHONPATH=src python -m scand_hst.mt.build_windows [--recs 100 101] [--out DIR]
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DS = ROOT.parent / "datasets" / "scand_stars_aligned"
UNI = DS / "v1_unified"
OUT_DEFAULT = DS / "v1_mt"
OBS_F, PRED_F, DT = 10, 20, 0.2
MAX_GAP_S, STRIDE_S, MAX_SPEED = 0.4, 1.0, 3.5
NB_RADIUS, N_NB = 10.0, 5
GRID = np.arange(OBS_F + PRED_F) * DT  # 0 .. 5.8 s


def split_map(recs):
    e = pd.read_parquet(DS / "v1_stage2" / "episodes.parquet")[["recording", "controlled_split"]].drop_duplicates("recording")
    known = {int(r): s for r, s in zip(e.recording, e.controlled_split)}
    out = {}
    for r in recs:
        if r in known:
            out[r] = (known[r], "episodes.parquet")
        else:
            h = int(hashlib.sha256(str(r).encode()).hexdigest(), 16) % 1000 / 1000
            out[r] = ("test" if h < .15 else "dev" if h < .30 else "train", "sha256_bucket")
    return out


def segs(t):
    brk = np.where(np.diff(t) > MAX_GAP_S)[0]
    return list(zip(np.r_[0, brk + 1], np.r_[brk, len(t) - 1]))


def build_rec(rec: int):
    d = pd.read_parquet(UNI / f"rec{rec}" / "lidar_kf_states.parquet")
    d = d[d.source == "observed"].sort_values(["kf_track", "t_ns"])
    S = []  # all observed segments (for neighbours); flag target-eligible
    for tid, g in d.groupby("kf_track"):
        t = g.t_ns.to_numpy() * 1e-9
        xy = g[["x_odom", "y_odom"]].to_numpy()
        cat = g.confirmed_at_time.to_numpy()
        final = bool(g.confirmed_final.iloc[0])
        for i0, i1 in segs(t):
            S.append(dict(track=int(tid), t=t[i0:i1 + 1], xy=xy[i0:i1 + 1], cat=cat[i0:i1 + 1], final=final))
    s_t0 = np.array([s["t"][0] for s in S]); s_t1 = np.array([s["t"][-1] for s in S])
    s_tr = np.array([s["track"] for s in S])
    rows, rej = [], {"speed": 0}
    for si, s in enumerate(S):
        dur = s["t"][-1] - s["t"][0]
        if not s["final"] or dur < GRID[-1]:
            continue
        for k in range(int((dur - GRID[-1]) // STRIDE_S) + 1):
            t0 = s["t"][0] + k * STRIDE_S
            tg = t0 + GRID
            tx = np.interp(tg, s["t"], s["xy"][:, 0]); ty = np.interp(tg, s["t"], s["xy"][:, 1])
            tgt = np.stack([tx, ty], 1)
            if (np.hypot(*np.diff(tgt, axis=0).T) / DT).max() > MAX_SPEED:
                rej["speed"] += 1
                continue
            t_obs0, t_last = tg[0], tg[OBS_F - 1]
            cand = np.where((s_t0 <= t_obs0) & (s_t1 >= t_last) & (s_tr != s["track"]))[0]
            nbs = []
            for ci in cand:
                c = S[ci]
                j = np.searchsorted(c["t"], t_last)  # confirmed_at_time at last obs row (<= t_last)
                if not c["cat"][max(min(j, len(c["t"]) - 1), 0)]:
                    continue
                nx = np.interp(tg[:OBS_F], c["t"], c["xy"][:, 0]); ny = np.interp(tg[:OBS_F], c["t"], c["xy"][:, 1])
                dist = float(np.hypot(nx[-1] - tgt[OBS_F - 1, 0], ny[-1] - tgt[OBS_F - 1, 1]))
                if dist <= NB_RADIUS and (np.hypot(*np.diff(np.stack([nx, ny], 1), axis=0).T) / DT).max() <= MAX_SPEED:
                    nbs.append((dist, c["track"], np.stack([nx, ny], 1)))
            nbs.sort(key=lambda x: x[0])
            nb = np.full((N_NB, OBS_F, 2), np.nan, np.float32)
            nb_id = np.full(N_NB, -1, np.int64)
            for q, (_, tr, xy) in enumerate(nbs[:N_NB]):
                nb[q] = xy; nb_id[q] = tr
            rows.append((rec, s["track"], int(round(t0 * 1e9)), tgt.astype(np.float32), nb, nb_id))
    return rows, rej


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recs", type=int, nargs="*")
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    recs = a.recs or sorted(int(p.name[3:]) for p in UNI.glob("rec*"))
    smap = split_map(recs)
    R, T, N, NID, REC, TR, T0, SP = [], [], [], [], [], [], [], []
    rej_tot = 0
    for r in recs:
        rows, rej = build_rec(r)
        rej_tot += rej["speed"]
        for (rec, tr, t0, tgt, nb, nid) in rows:
            REC.append(rec); TR.append(tr); T0.append(t0); T.append(tgt); N.append(nb); NID.append(nid); SP.append(smap[rec][0])
        print(f"rec{r}: {len(rows)} windows ({smap[r][0]})", flush=True)
    np.savez_compressed(out / "windows.npz", rec=np.array(REC), track=np.array(TR), t0_ns=np.array(T0, np.int64),
                        split=np.array(SP), target=np.stack(T), nb_obs=np.stack(N), nb_track=np.stack(NID))
    (out / "split_manifest.json").write_text(json.dumps({str(r): {"split": s, "source": src} for r, (s, src) in smap.items()}, indent=1))
    cfg = dict(OBS_F=OBS_F, PRED_F=PRED_F, DT=DT, MAX_GAP_S=MAX_GAP_S, STRIDE_S=STRIDE_S, MAX_SPEED=MAX_SPEED,
               NB_RADIUS=NB_RADIUS, N_NB=N_NB, windows=len(REC), rejected_speed=rej_tot,
               by_split={s: int((np.array(SP) == s).sum()) for s in ("train", "dev", "test")})
    (out / "window_config.json").write_text(json.dumps(cfg, indent=1))
    print(cfg)


if __name__ == "__main__":
    main()
