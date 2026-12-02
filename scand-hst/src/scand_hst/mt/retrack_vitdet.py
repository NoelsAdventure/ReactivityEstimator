"""Re-track the ViTDet-H + HMR2.0b camera detections (v2_best) in the odom ground plane (past-only).

The original v2_best ids come from a plain image-IoU tracker (167,488 ids, heavily fragmented). Here each frame's
detections (HMR2 ground position in odom, +0.22 m forward correction along the robot heading for the known HMR2 offset)
are associated to constant-velocity Kalman tracks in odom coordinates:
  * range gate: rows with HMR2 range > MAX_RANGE are ignored (depth validated only to ~16 m)
  * cost = Mahalanobis^2 / 9.21 - 0.5 * IoU(last box, box); accept if Mahalanobis^2 <= 9.21 (chi2, 2 dof)
  * R = (0.35 + 0.06 * range)^2 (HMR2 depth error grows with range); process accel noise Q_ACC
  * a track unseen for > MAX_COAST_S is closed; Kalman states are used ONLY for association, windows use raw positions
Output: datasets/scand_stars_aligned/v1_mt_vit/rec<N>/tracks.parquet (row = v2_best row index `src_row`, new `vtrack`, corrected `px,py`).
Run: PYTHONPATH=src python -m scand_hst.mt.retrack_vitdet [--recs ...]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[3]
DS = ROOT.parent / "datasets" / "scand_stars_aligned"
BEST, OUT = DS / "v2_best", DS / "v1_mt_vit"
MAX_RANGE, FWD_CORR, MAX_COAST_S, Q_ACC, CHI2 = 20.0, 0.22, 0.6, 1.5, 9.21


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


class Trk:
    def __init__(self, tid, t, xy, box):
        self.id, self.t, self.box = tid, t, box
        self.x = np.array([xy[0], xy[1], 0.0, 0.0]); self.P = np.diag([0.5, 0.5, 4.0, 4.0]); self.last_obs = t

    def predict(self, t):
        dt = t - self.t
        F = np.eye(4); F[0, 2] = F[1, 3] = dt
        q = Q_ACC ** 2
        Q = q * np.array([[dt**4 / 4, 0, dt**3 / 2, 0], [0, dt**4 / 4, 0, dt**3 / 2], [dt**3 / 2, 0, dt**2, 0], [0, dt**3 / 2, 0, dt**2]])
        self.x = F @ self.x; self.P = F @ self.P @ F.T + Q; self.t = t

    def update(self, z, r, box):
        H = np.zeros((2, 4)); H[0, 0] = H[1, 1] = 1
        R = np.eye(2) * r**2
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - H @ self.x); self.P = (np.eye(4) - K @ H) @ self.P
        self.last_obs, self.box = self.t, box

    def maha2(self, z, r):
        S = self.P[:2, :2] + np.eye(2) * r**2
        d = z - self.x[:2]
        return float(d @ np.linalg.solve(S, d))


def track_rec(rec: int):
    d = pd.read_parquet(BEST / f"rec{rec}" / "camera_people_best.parquet")
    if len(d) == 0:
        return None
    d = d.reset_index().rename(columns={"index": "src_row"})
    d["rx_c"] = d.rx + FWD_CORR
    d["rng"] = np.hypot(d.rx_c, d.ry)
    d["px"] = d.rob_x + np.cos(d.rob_a) * d.rx_c - np.sin(d.rob_a) * d.ry
    d["py"] = d.rob_y + np.sin(d.rob_a) * d.rx_c + np.cos(d.rob_a) * d.ry
    d = d[(d.rng <= MAX_RANGE) & d.px.notna()].sort_values("t_ns").reset_index(drop=True)
    tracks, nid, out = [], 0, np.full(len(d), -1, np.int64)
    for t_ns, g in d.groupby("t_ns", sort=True):
        t = t_ns * 1e-9
        for tr in tracks:
            tr.predict(t)
        tracks = [tr for tr in tracks if t - tr.last_obs <= MAX_COAST_S]
        idx = g.index.to_numpy()
        Z = g[["px", "py"]].to_numpy(); B = g[["x0", "y0", "x1", "y1"]].to_numpy(); R = 0.35 + 0.06 * g.rng.to_numpy()
        asg = {}
        if tracks:
            C = np.full((len(tracks), len(idx)), 1e6)
            for a, tr in enumerate(tracks):
                for j in range(len(idx)):
                    m = tr.maha2(Z[j], R[j])
                    if m <= CHI2:
                        C[a, j] = m / CHI2 - 0.5 * iou(tr.box, B[j])
            ri, ci = linear_sum_assignment(C)
            asg = {j: a for a, j in zip(ri, ci) if C[a, j] < 1e5}
        for j in range(len(idx)):
            if j in asg:
                tr = tracks[asg[j]]; tr.update(Z[j], R[j], B[j])
            else:
                tr = Trk(nid, t, Z[j], B[j]); nid += 1; tracks.append(tr)
            out[idx[j]] = tr.id
    d["vtrack"] = out
    return d[["src_row", "t_ns", "vtrack", "score", "px", "py", "rng", "rob_x", "rob_y", "rob_a", "body_yaw", "head_yaw"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recs", type=int, nargs="*")
    a = ap.parse_args()
    recs = a.recs or sorted(int(p.name[3:]) for p in BEST.glob("rec*") if (p / "camera_people_best.parquet").exists())
    n6_old = n6_new = 0
    for r in recs:
        df = track_rec(r)
        if df is None or len(df) == 0:
            print(f"rec{r}: no detections"); continue
        (OUT / f"rec{r}").mkdir(parents=True, exist_ok=True)
        df.to_parquet(OUT / f"rec{r}" / "tracks.parquet", index=False)
        for tid, g in df.groupby("vtrack"):
            t = np.sort(g.t_ns.to_numpy()) * 1e-9
            brk = np.where(np.diff(t) > 0.4)[0]; st = np.r_[0, brk + 1]; en = np.r_[brk, len(t) - 1]
            n6_new += int(((t[en] - t[st]) >= 5.8).sum())
        print(f"rec{r}: {len(df)} rows, {df.vtrack.nunique()} tracks", flush=True)
    print("segments >= 5.8 s (continuous, range<=20 m):", n6_new)


if __name__ == "__main__":
    main()
