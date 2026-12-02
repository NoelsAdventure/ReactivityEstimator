"""Past-only constant-velocity Kalman tracker over the cached VoxelNeXt detections (JRMOT principles: predicted-motion gating, joint (Hungarian) assignment with a dummy 'no match' option, tentative/confirmed
births, bounded coasting). Detections come from v1_bulk/rec<N>/lidar_det.parquet (score >= SCORE_MIN, odom-frame centres ox, oy); nothing is re-detected. Causal: the state at scan k uses scans <= k only.
Outputs v1_unified/rec<N>/lidar_kf_obs.parquet (one row per detection, with its KF track id) and lidar_kf_states.parquet (one row per track per scan, source = observed | predicted).
This is a JRMOT-INSPIRED simplification: no JPDA, no appearance features; one Kalman filter per track on lidar positions only.
Usage: python -m scand_hst.unify_lidar --recording 67"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment

WS = Path(__file__).resolve().parents[3]; BULK = WS / "datasets/scand_stars_aligned/v1_bulk"; UNI = WS / "datasets/scand_stars_aligned/v1_unified"
SCORE_MIN, SIG_A, SIG_M, SIG_V0 = 0.3, 1.0, 0.30, 1.5  # detection score floor; process accel std (m/s^2); measurement std (m); initial velocity std (m/s)
GATE_D2, GATE_M, N_INIT, INIT_WIN, MAX_AGE = 9.21, 2.5, 3, 5, 15  # chi2(2) 99%; hard distance cap (m); hits to confirm within INIT_WIN scans; max consecutive misses


class Trk:
    __slots__ = ("id", "x", "P", "t", "hits", "age", "miss", "confirmed", "born")

    def __init__(self, id_, z, t, k):
        self.id, self.t, self.hits, self.age, self.miss, self.confirmed, self.born = id_, t, 1, 1, 0, False, k
        self.x = np.array([z[0], z[1], 0.0, 0.0]); self.P = np.diag([SIG_M ** 2, SIG_M ** 2, SIG_V0 ** 2, SIG_V0 ** 2])

    def predict(self, t):
        dt = (t - self.t) / 1e9; self.t = t
        F = np.eye(4); F[0, 2] = F[1, 3] = dt; q = SIG_A ** 2
        Q = q * np.array([[dt ** 4 / 4, 0, dt ** 3 / 2, 0], [0, dt ** 4 / 4, 0, dt ** 3 / 2], [dt ** 3 / 2, 0, dt ** 2, 0], [0, dt ** 3 / 2, 0, dt ** 2]])
        self.x = F @ self.x; self.P = F @ self.P @ F.T + Q

    def S(self):
        return self.P[:2, :2] + np.eye(2) * SIG_M ** 2

    def update(self, z):
        H = np.zeros((2, 4)); H[0, 0] = H[1, 1] = 1; S = self.S(); K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.x[:2]); self.P = (np.eye(4) - K @ H) @ self.P
        self.hits += 1; self.miss = 0


def run(rec, out_root=UNI):
    det = pd.read_parquet(BULK / f"rec{rec}/lidar_det.parquet"); det = det[det.score >= SCORE_MIN].sort_values(["scan", "t_ns"]).reset_index()
    trks, nid, obs, states = [], 0, [], []
    for k, g in det.groupby("scan", sort=True):
        t = int(g.t_ns.iloc[0]); Z = g[["ox", "oy"]].values
        for tr in trks: tr.predict(t); tr.age += 1
        if trks and len(Z):
            C = np.full((len(trks), len(Z)), 1e6)
            for i, tr in enumerate(trks):
                S = np.linalg.inv(tr.S()); d = Z - tr.x[:2]; d2 = np.einsum("ni,ij,nj->n", d, S, d); ok = (d2 <= GATE_D2) & (np.linalg.norm(d, axis=1) <= GATE_M); C[i, ok] = d2[ok]
            r, c = linear_sum_assignment(C); pairs = [(i, j) for i, j in zip(r, c) if C[i, j] < 1e5]
        else: pairs = []
        mi, mj = {i: j for i, j in pairs}, {j: i for i, j in pairs}
        for i, tr in enumerate(trks):
            if i in mi: tr.update(Z[mi[i]]); obs.append((int(g["index"].iloc[mi[i]]), tr.id))
            else: tr.miss += 1
        for j in range(len(Z)):
            if j not in mj: trks.append(Trk(nid, Z[j], t, k)); obs.append((int(g["index"].iloc[j]), nid)); nid += 1
        for tr in trks:
            if not tr.confirmed and tr.hits >= N_INIT: tr.confirmed = True
        keep = []
        for tr in trks:
            dead = (not tr.confirmed and (tr.age > INIT_WIN and tr.hits < N_INIT)) or tr.miss > MAX_AGE
            if not dead: keep.append(tr)
        trks = keep
        for tr in trks:
            states.append((tr.id, int(k), t, tr.x[0], tr.x[1], tr.x[2], tr.x[3], float(np.sqrt(tr.P[0, 0])), "observed" if tr.miss == 0 else "predicted", tr.confirmed))
    o = pd.DataFrame(obs, columns=["det_row", "kf_track"]).set_index("det_row"); ob = det.set_index("index").join(o, how="left")[["scan", "t_ns", "score", "ox", "oy", "kf_track"]].reset_index().rename(columns={"index": "det_row"})
    st = pd.DataFrame(states, columns=["kf_track", "scan", "t_ns", "x_odom", "y_odom", "vx", "vy", "sigma_pos", "source", "confirmed_at_time"])
    fin = st.groupby("kf_track").confirmed_at_time.max(); st["confirmed_final"] = st.kf_track.map(fin); ob["confirmed_final"] = ob.kf_track.map(fin).fillna(False)
    d = Path(out_root) / f"rec{rec}"; d.mkdir(parents=True, exist_ok=True); ob.to_parquet(d / "lidar_kf_obs.parquet", index=False); st.to_parquet(d / "lidar_kf_states.parquet", index=False)
    meta = {"recording": rec, "detections": int(len(ob)), "tracks": int(ob.kf_track.nunique()), "confirmed_tracks": int(fin.sum()), "params": {"SCORE_MIN": SCORE_MIN, "SIG_A": SIG_A, "SIG_M": SIG_M, "GATE_D2": GATE_D2, "GATE_M": GATE_M, "N_INIT": N_INIT, "MAX_AGE": MAX_AGE}}
    (d / "lidar_kf_meta.json").write_text(json.dumps(meta)); return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--recording", type=int, required=True); print(run(ap.parse_args().recording))
