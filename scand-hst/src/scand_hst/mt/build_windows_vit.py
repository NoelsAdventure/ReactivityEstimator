"""2 s obs + 4 s future windows from ViTDet-H + HMR2.0b camera tracks (re-tracked in odom, retrack_vitdet.py) WITH pose.

Positions: HMR2 ground position (+0.22 m forward correction) in odom, raw (no smoothing). Same window protocol as the
LiDAR/camera builders (continuous segments, gaps <= 0.4 s, 5 fps grid, linear interpolation inside segments only,
1 s speed check, neighbours = observation frames only, split by recording).

Pose (visual cue): HMR2 17 COCO 3D joints (model frame: x right, y down, z forward, metres) -> robot frame (x=z, y=-x,
up=-y) -> odom axes with the robot heading at the row time; stored as offsets from the mid-hip in metres (z up), in the
order UID (Multi-Transmotion unified joint ids, paper Table 6):
  0 pelvis(mid-hip) 1 R_hip 2 R_knee 3 R_ankle 6 L_hip 7 L_knee 8 L_ankle 13 neck(mid-shoulder) 15 L_shoulder 16 L_elbow
  17 L_wrist 20 R_shoulder 21 R_elbow 22 R_wrist 32 R_eye 33 L_eye 37 nose.
Ears have no unified id. Pose offsets are interpolated to the grid like positions. Global pose (pelvis position added)
is formed at evaluation time.
Run: PYTHONPATH=src python -m scand_hst.mt.build_windows_vit
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scand_hst.mt.build_windows import GRID, MAX_GAP_S, N_NB, NB_RADIUS, OBS_F, STRIDE_S, split_map
from scand_hst.mt.retrack_vitdet import BEST, OUT as TRK

DS = BEST.parent
OUT_DEFAULT = DS / "v1_mt_vit"
MAX_SPEED_1S = 3.0
UID = [0, 1, 2, 3, 6, 7, 8, 13, 15, 16, 17, 20, 21, 22, 32, 33, 37]
# COCO17: 0 nose 1 Leye 2 Reye 3 Lear 4 Rear 5 Lsho 6 Rsho 7 Lelb 8 Relb 9 Lwri 10 Rwri 11 Lhip 12 Rhip 13 Lknee 14 Rknee 15 Lank 16 Rank
SRC = {1: 12, 2: 14, 3: 16, 6: 11, 7: 13, 8: 15, 15: 5, 16: 7, 17: 9, 20: 6, 21: 8, 22: 10, 32: 2, 33: 1, 37: 0}


def pose_odom(k3, rob_a):
    """k3 [n,17,3] HMR2 model frame, rob_a [n] -> [n,17(UID),3] mid-hip-relative odom-axes offsets (z up)."""
    hip = (k3[:, 11] + k3[:, 12]) / 2
    sh = (k3[:, 5] + k3[:, 6]) / 2
    cols = []
    for u in UID:
        if u == 0:
            p = hip
        elif u == 13:
            p = sh
        else:
            p = k3[:, SRC[u]]
        cols.append(p - hip)
    d = np.stack(cols, 1)  # camera axes
    xr, yr, zu = d[..., 2], -d[..., 0], -d[..., 1]
    c, s = np.cos(rob_a)[:, None], np.sin(rob_a)[:, None]
    return np.stack([c * xr - s * yr, s * xr + c * yr, zu], -1).astype(np.float32)


def segs(t):
    brk = np.where(np.diff(t) > MAX_GAP_S)[0]
    return list(zip(np.r_[0, brk + 1], np.r_[brk, len(t) - 1]))


def interp_pose(s, tg):
    n = len(tg)
    flat = s["pose"].reshape(len(s["t"]), -1)
    return np.stack([np.interp(tg, s["t"], flat[:, i]) for i in range(flat.shape[1])], 1).reshape(n, len(UID), 3).astype(np.float32)


def build_rec(rec, stride=STRIDE_S):
    f = TRK / f"rec{rec}" / "tracks.parquet"
    if not f.exists():
        return [], {"speed": 0}
    d = pd.read_parquet(f).sort_values(["vtrack", "t_ns"]).drop_duplicates(["vtrack", "t_ns"]).reset_index(drop=True)
    k3 = np.load(BEST / f"rec{rec}" / "kp.npz")["kp3d"][d.src_row.to_numpy()]
    ok = ~np.isnan(k3).any((1, 2))
    d, k3 = d[ok].reset_index(drop=True), k3[ok]
    pose = pose_odom(k3, d.rob_a.to_numpy())
    S = []
    for tid, g in d.groupby("vtrack"):
        ii = g.index.to_numpy()
        t = g.t_ns.to_numpy() * 1e-9
        for i0, i1 in segs(t):
            sl = ii[i0:i1 + 1]
            S.append(dict(track=int(tid), t=t[i0:i1 + 1], xy=d.loc[sl, ["px", "py"]].to_numpy(), pose=pose[sl], score=d.score.to_numpy()[sl]))
    s_t0 = np.array([s["t"][0] for s in S]); s_t1 = np.array([s["t"][-1] for s in S]); s_tr = np.array([s["track"] for s in S])
    rows, rej = [], {"speed": 0}

    def gxy(s, tg):
        return np.stack([np.interp(tg, s["t"], s["xy"][:, 0]), np.interp(tg, s["t"], s["xy"][:, 1])], 1)

    for s in S:
        dur = s["t"][-1] - s["t"][0]
        if dur < GRID[-1] or len(s["t"]) < 8:
            continue
        for k in range(int((dur - GRID[-1]) // stride) + 1):
            tg = s["t"][0] + k * stride + GRID
            tgt = gxy(s, tg)
            if np.linalg.norm(tgt[5:] - tgt[:-5], axis=1).max() > MAX_SPEED_1S:
                rej["speed"] += 1; continue
            cand = np.where((s_t0 <= tg[0]) & (s_t1 >= tg[OBS_F - 1]) & (s_tr != s["track"]))[0]
            nbs = []
            for ci in cand:
                nxy = gxy(S[ci], tg[:OBS_F])
                dist = float(np.linalg.norm(nxy[-1] - tgt[OBS_F - 1]))
                if dist <= NB_RADIUS and np.linalg.norm(nxy[5:] - nxy[:-5], axis=1).max() <= MAX_SPEED_1S:
                    nbs.append((dist, ci, nxy))
            nbs.sort(key=lambda x: x[0])
            nb = np.full((N_NB, OBS_F, 2), np.nan, np.float32); nid = np.full(N_NB, -1, np.int64)
            pnb = np.full((N_NB, OBS_F, len(UID), 3), np.nan, np.float32)
            for q, (_, ci, xy) in enumerate(nbs[:N_NB]):
                nb[q] = xy; nid[q] = S[ci]["track"]; pnb[q] = interp_pose(S[ci], tg[:OBS_F])
            pt = interp_pose(s, tg[:OBS_F])
            rows.append((rec, s["track"], int(round(tg[0] * 1e9)), tgt.astype(np.float32), nb, nid, pt, pnb))
    return rows, rej


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recs", type=int, nargs="*")
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--stride-s", type=float, default=STRIDE_S)
    ap.add_argument("--only-split", default=None, help="keep only recordings of this split (e.g. train)")
    ap.add_argument("--fp16-pose", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    recs = a.recs or sorted(int(p.name[3:]) for p in TRK.glob("rec*"))
    smap = split_map(recs)
    if a.only_split:
        recs = [r for r in recs if smap[r][0] == a.only_split]
    names = ("rec", "track", "t0", "tgt", "nb", "nid", "pt", "pnb", "sp")
    L = {k: [] for k in names}
    rej_tot = 0
    for r in recs:
        rows, rej = build_rec(r, a.stride_s); rej_tot += rej["speed"]
        for row in rows:
            for k, v in zip(names, (*row, smap[row[0]][0])):
                L[k].append(v)
        print(f"rec{r}: {len(rows)} windows ({smap[r][0]})", flush=True)
    np.savez_compressed(out / "windows.npz", rec=np.array(L["rec"]), track=np.array(L["track"]), t0_ns=np.array(L["t0"], np.int64), split=np.array(L["sp"]),
                        target=np.stack(L["tgt"]), nb_obs=np.stack(L["nb"]), nb_track=np.stack(L["nid"]), pose_t=np.stack(L["pt"]).astype(np.float16 if a.fp16_pose else np.float32), pose_nb=np.stack(L["pnb"]).astype(np.float16 if a.fp16_pose else np.float32))
    (out / "split_manifest.json").write_text(json.dumps({str(r): {"split": s, "source": src} for r, (s, src) in smap.items()}, indent=1))
    sp = np.array(L["sp"])
    cfg = dict(stride_s=a.stride_s, only_split=a.only_split, source="vitdet_h_hmr2_retracked_odom", MAX_SPEED_1S=MAX_SPEED_1S, MAX_GAP_S=MAX_GAP_S, STRIDE_S=STRIDE_S, windows=len(sp), rejected_speed=rej_tot,
               by_split={s: int((sp == s).sum()) for s in ("train", "dev", "test")}, tracks=len(set(zip(L["rec"], L["track"]))), recordings=len(set(L["rec"])), UID=UID)
    (out / "window_config.json").write_text(json.dumps(cfg, indent=1))
    print(cfg)


if __name__ == "__main__":
    main()
