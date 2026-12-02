"""Observed-only 2 s windows (ViTDet-H + HMR2 tracks, pose, neighbours) for STARS-labelled people, for the Multi-Transmotion latent figure.

STARS person (v1_match verified/probable, YOLO camera track boxes per episode row) -> ViTDet-H detection by image IoU >= 0.5 at the nearest frame
(|dt| <= 0.1 s) -> re-tracked ViTDet track id (retrack_vitdet tracks.parquet src_row) by majority vote (>= 60% of the rows with a box must agree).
Window = the LATEST 10-frame (2 s, 5 fps, gaps <= 0.4 s) stretch of that track that ends inside the episode time span; neighbours and pose built as in
build_windows_vit. Only observed data is stored (future frames NaN). Labels (not used here): robot-person = released STARS class, person-robot = rule-v2.
Output: v1_mt_vit/behaviour_windows.npz + behaviour_meta.parquet.
Run: PYTHONPATH=src python -m scand_hst.mt.behaviour_windows
"""
import numpy as np
import pandas as pd

from scand_hst.mt.build_windows import GRID, N_NB, NB_RADIUS, OBS_F
from scand_hst.mt.build_windows_vit import BEST, MAX_SPEED_1S, OUT_DEFAULT, UID, interp_pose, pose_odom, segs
from scand_hst.mt.retrack_vitdet import OUT as TRK

M = BEST.parent / "v1_match"


def iou(a, B):
    ix = np.clip(np.minimum(a[2], B[:, 2]) - np.maximum(a[0], B[:, 0]), 0, None); iy = np.clip(np.minimum(a[3], B[:, 3]) - np.maximum(a[1], B[:, 1]), 0, None)
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - inter + 1e-9)


def segments(rec):
    d = pd.read_parquet(TRK / f"rec{rec}" / "tracks.parquet").sort_values(["vtrack", "t_ns"]).drop_duplicates(["vtrack", "t_ns"]).reset_index(drop=True)
    k3 = np.load(BEST / f"rec{rec}" / "kp.npz")["kp3d"][d.src_row.to_numpy()]
    ok = ~np.isnan(k3).any((1, 2)); d, k3 = d[ok].reset_index(drop=True), k3[ok]
    pose = pose_odom(k3, d.rob_a.to_numpy()); S = []
    for tid, g in d.groupby("vtrack"):
        ii = g.index.to_numpy(); t = g.t_ns.to_numpy() * 1e-9
        for i0, i1 in segs(t):
            sl = ii[i0:i1 + 1]
            S.append(dict(track=int(tid), t=t[i0:i1 + 1], xy=d.loc[sl, ["px", "py"]].to_numpy(), pose=pose[sl]))
    return S


def main():
    pm = pd.read_parquet(M / "person_matches.parquet"); pf = pd.read_parquet(M / "person_frame_alignment.parquet")
    keep = pm[pm.status.isin(["verified", "probable"])][["episode", "person", "split", "recording", "label", "status"]]
    pf = pf.merge(keep[["episode", "person"]], on=["episode", "person"])
    out = {k: [] for k in ("rec", "track", "t0", "target", "nb", "nid", "pt", "pnb")}; meta = []; rej = dict(no_cam=0, no_vote=0, no_window=0)
    for rec, g_rec in pf.groupby("recording"):
        f = BEST / f"rec{rec}" / "camera_people_best.parquet"
        if not f.exists() or not (TRK / f"rec{rec}" / "tracks.parquet").exists():
            rej["no_cam"] += g_rec.groupby(["episode", "person"]).ngroups; continue
        raw = pd.read_parquet(f); tr = pd.read_parquet(TRK / f"rec{rec}" / "tracks.parquet")
        src2v = dict(zip(tr.src_row.to_numpy(), tr.vtrack.to_numpy()))
        ft = np.sort(raw.t_ns.unique()); fidx = {t: np.where(raw.t_ns.to_numpy() == t)[0] for t in ft}
        box = raw[["x0", "y0", "x1", "y1"]].to_numpy()
        S = segments(rec); s_t0 = np.array([s["t"][0] for s in S]); s_t1 = np.array([s["t"][-1] for s in S]); s_tr = np.array([s["track"] for s in S])

        def gxy(s, tg):
            return np.stack([np.interp(tg, s["t"], s["xy"][:, 0]), np.interp(tg, s["t"], s["xy"][:, 1])], 1)
        for (ep, pid), g in g_rec.groupby(["episode", "person"]):
            votes = {}; nb = 0
            for r in g[g.present & g.x0.notna()].itertuples():
                nb += 1; j = np.searchsorted(ft, r.t_ns); c = [ft[x] for x in (j - 1, j) if 0 <= x < len(ft)]
                if not c: continue
                t = min(c, key=lambda x: abs(x - r.t_ns))
                if abs(t - r.t_ns) > 1e8: continue
                ii = fidx[t]; q = iou(np.array([r.x0, r.y0, r.x1, r.y1]), box[ii]); b = q.argmax()
                if q[b] >= 0.5 and ii[b] in src2v: votes[src2v[ii[b]]] = votes.get(src2v[ii[b]], 0) + 1
            if not votes or max(votes.values()) < 0.6 * max(nb, 1):
                rej["no_vote"] += 1; continue
            trk = max(votes, key=votes.get); t_lo, t_hi = g.t_ns.min() * 1e-9, g.t_ns.max() * 1e-9
            found = None
            for te in np.arange(t_hi, t_lo + GRID[OBS_F - 1] - 1e-6, -0.2):
                tg = te - GRID[OBS_F - 1] + GRID[:OBS_F]
                ok = np.where((s_tr == trk) & (s_t0 <= tg[0]) & (s_t1 >= tg[-1]))[0]
                if len(ok): found = (te, tg, ok[0]); break
            if found is None:
                rej["no_window"] += 1; continue
            te, tg, si = found; s = S[si]; xy = gxy(s, tg)
            cand = np.where((s_t0 <= tg[0]) & (s_t1 >= tg[-1]) & (s_tr != trk))[0]; nbs = []
            for ci in cand:
                nxy = gxy(S[ci], tg); dist = float(np.linalg.norm(nxy[-1] - xy[-1]))
                if dist <= NB_RADIUS and np.linalg.norm(nxy[5:] - nxy[:-5], axis=1).max() <= MAX_SPEED_1S: nbs.append((dist, ci, nxy))
            nbs.sort(key=lambda x: x[0])
            nbo = np.full((N_NB, OBS_F, 2), np.nan, np.float32); nid = np.full(N_NB, -1, np.int64); pnb = np.full((N_NB, OBS_F, len(UID), 3), np.nan, np.float32)
            for q, (_, ci, nx) in enumerate(nbs[:N_NB]):
                nbo[q] = nx; nid[q] = S[ci]["track"]; pnb[q] = interp_pose(S[ci], tg)
            tgt = np.full((30, 2), np.nan, np.float32); tgt[:OBS_F] = xy
            for k, v in zip(out, (rec, trk, int(round(tg[0] * 1e9)), tgt, nbo, nid, interp_pose(s, tg), pnb)): out[k].append(v)
            meta.append(dict(episode=ep, person=pid, vtrack=int(trk), vote_frac=votes[trk] / max(nb, 1), end_before_episode_end_s=float(t_hi - te)))
    np.savez_compressed(OUT_DEFAULT / "behaviour_windows.npz", rec=np.array(out["rec"]), track=np.array(out["track"]), t0_ns=np.array(out["t0"], np.int64), target=np.stack(out["target"]),
                        nb_obs=np.stack(out["nb"]), nb_track=np.stack(out["nid"]), pose_t=np.stack(out["pt"]), pose_nb=np.stack(out["pnb"]),
                        split=np.array(["test"] * len(out["rec"])))
    m = pd.DataFrame(meta).merge(keep, on=["episode", "person"]); m.to_parquet(OUT_DEFAULT / "behaviour_meta.parquet")
    print(len(m), "windows;", rej, "\n", m.groupby(["status", "label"]).size().unstack(fill_value=0), "\nend offset s:", m.end_before_episode_end_s.describe().round(2).to_dict())


if __name__ == "__main__":
    main()
