"""Radius stream for ACI-weighted forecast attention, step 1: continuous camera person tracks with HMR2 positions on all 78 STARS recordings,
cut into HST forecast windows that are scored against where the track really went.

Tracks: identity = v1 ByteTrack id (v1_bulk/rec<N>/camera_people.parquet); position = the v2_best ViTDet-H + HMR2 box on the SAME image (same t_ns,
best IoU >= 0.5), pelvis ground position (rx, ry, robot frame of that image) + 0.22 m forward, converted to odom with that image's robot pose
(same convention as timeline_link.py). Rejected: v1 boxes cut off at the image bottom, positions beyond 30 m.
Windows: a forecast is issued every 1 s along a track, from 2 s after its first point. History = 7 samples at 3 Hz (t_issue - 2 s .. t_issue), linear
interpolation only between points <= 1 s apart (else NaN); the current sample and >= 4 of the 7 must exist. Targets = t_issue + k/3 s, k = 1..12
(the same 12 steps as the forecast rows of the v1_stage2_fc store); a target exists only if the track has points on both sides within 1 s
(never invented). Windows with no target are dropped (they would never update ACI). Neighbours: up to 5 other tracks of the same recording with
a valid current sample, nearest at t_issue within 30 m. Split = the store's controlled_split of the recording.
Output: datasets/scand_stars_aligned/v1_stage2/camhmr_aci/windows.npz + tracks.parquet.
Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; python stage2/camhmr_windows.py"""
from pathlib import Path
import numpy as np, pandas as pd

WS = Path(__file__).resolve().parents[2]; B = WS / "datasets/scand_stars_aligned"; OUTD = B / "v1_stage2/camhmr_aci"; OUTD.mkdir(parents=True, exist_ok=True)
FWD, MAX_RANGE, IOU, GAP = 0.22, 30.0, 0.5, 1.0
DT = 1 / 3; HIST = np.arange(-6, 1) * DT; FUT = np.arange(1, 13) * DT; HOP = 1.0; NNB = 5


def link(rec):
    v1 = pd.read_parquet(B / f"v1_bulk/rec{rec}/camera_people.parquet", columns=["t_ns", "track", "x0", "y0", "x1", "y1", "truncated_bottom"])
    v1 = v1[~v1.truncated_bottom.astype(bool)].reset_index(drop=True); v1["i1"] = np.arange(len(v1))
    v2 = pd.read_parquet(B / f"v2_best/rec{rec}/camera_people_best.parquet", columns=["t_ns", "x0", "y0", "x1", "y1", "rx", "ry", "rob_x", "rob_y", "rob_a"])
    m = v1.merge(v2, on="t_ns", suffixes=("", "_2"))
    ix = (np.minimum(m.x1, m.x1_2) - np.maximum(m.x0, m.x0_2)).clip(lower=0); iy = (np.minimum(m.y1, m.y1_2) - np.maximum(m.y0, m.y0_2)).clip(lower=0); it = ix * iy
    m["iou"] = it / ((m.x1 - m.x0) * (m.y1 - m.y0) + (m.x1_2 - m.x0_2) * (m.y1_2 - m.y0_2) - it)
    m = m[m.iou >= IOU].sort_values("iou").drop_duplicates("i1", keep="last")
    fx, fy = m.rx + FWD, m.ry; m = m[np.hypot(fx, fy) <= MAX_RANGE]; fx, fy = m.rx + FWD, m.ry
    c, s = np.cos(m.rob_a), np.sin(m.rob_a)
    out = pd.DataFrame({"rec": rec, "track": m.track.values, "t_ns": m.t_ns.values, "ox": (m.rob_x + c * fx - s * fy).values, "oy": (m.rob_y + s * fx + c * fy).values})
    return out.sort_values(["track", "t_ns"]).drop_duplicates(["track", "t_ns"]).reset_index(drop=True)


def sample(t, xy, tq):
    """Linear interpolation at tq, NaN outside the track or across a gap > GAP s."""
    out = np.full((len(tq), 2), np.nan, np.float32); j = np.searchsorted(t, tq)
    for q, (tt, jj) in enumerate(zip(tq, j)):
        if jj < len(t) and abs(t[jj] - tt) < 1e-6: out[q] = xy[jj]; continue
        if jj == 0 or jj == len(t) or t[jj] - t[jj - 1] > GAP: continue
        w = (tt - t[jj - 1]) / (t[jj] - t[jj - 1]); out[q] = (1 - w) * xy[jj - 1] + w * xy[jj]
    return out


def main():
    ep = pd.read_parquet(B / "v1_stage2/episodes.parquet"); z = np.load(B / "v1_stage2/stage2_v1.npz")
    assert (ep.episode.values == z["episode"]).all(); rs = pd.Series(ep.controlled_split.values, index=z["recording"]).groupby(level=0).first()
    W = {k: [] for k in ("rec", "track", "t_issue_ns", "split", "hist", "nb", "gt", "rob_hist", "rob_now", "rob_v", "dist")}; tracks = []
    for rec in sorted(rs.index):
        tr = link(int(rec)); tracks.append(tr); o = np.load(B / f"v1_bulk/rec{rec}/odom.npz")["odom"]
        T = {k: ((g.t_ns.values - 0) * 1e-9, g[["ox", "oy"]].values.astype(np.float32)) for k, g in tr.groupby("track")}
        nw = 0
        for k, (t, xy) in T.items():
            if t[-1] - t[0] < 2.0 + DT: continue
            for ti in np.arange(t[0] + 2.0, t[-1] - DT + 1e-9, HOP):
                h = sample(t, xy, ti + HIST)
                if not np.isfinite(h[-1, 0]) or np.isfinite(h[:, 0]).sum() < 4: continue
                g = sample(t, xy, ti + FUT)
                if not np.isfinite(g[:, 0]).any(): continue
                cand = []
                for k2, (t2, xy2) in T.items():
                    if k2 == k or t2[0] > ti or t2[-1] < ti: continue
                    h2 = sample(t2, xy2, ti + HIST)
                    if np.isfinite(h2[-1, 0]) and np.linalg.norm(h2[-1] - h[-1]) <= 30: cand.append((np.linalg.norm(h2[-1] - h[-1]), h2))
                nb = np.full((NNB, 7, 2), np.nan, np.float32)
                for q, (_, h2) in enumerate(sorted(cand, key=lambda x: x[0])[:NNB]): nb[q] = h2
                tt = (o[:, 0] * 1e-9); rh = np.stack([np.interp(ti + HIST, tt, o[:, 1]), np.interp(ti + HIST, tt, o[:, 2])], -1).astype(np.float32)
                r1 = np.array([np.interp(ti - 1.0, tt, o[:, 1]), np.interp(ti - 1.0, tt, o[:, 2])])
                for key, val in (("rec", int(rec)), ("track", int(k)), ("t_issue_ns", int(round(ti * 1e9))), ("split", rs[rec]), ("hist", h), ("nb", nb), ("gt", g), ("rob_hist", rh),
                                 ("rob_now", rh[-1]), ("rob_v", (rh[-1] - r1).astype(np.float32)), ("dist", float(np.linalg.norm(h[-1] - rh[-1])))):
                    W[key].append(val)
                nw += 1
        print(f"rec {rec} ({rs[rec]}): {len(T)} linked tracks, {nw} windows", flush=True)
    W = {k: np.array(v) for k, v in W.items()}
    np.savez_compressed(OUTD / "windows.npz", **W); pd.concat(tracks, ignore_index=True).to_parquet(OUTD / "tracks.parquet")
    sc = np.isfinite(W["gt"][..., 0])
    print("windows", len(W["rec"]), {s: int((W["split"] == s).sum()) for s in ("train", "dev", "test")}, "| scored share per horizon", sc.mean(0).round(2), "| median dist", float(np.median(W["dist"])))


if __name__ == "__main__": main()
