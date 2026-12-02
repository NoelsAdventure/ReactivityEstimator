"""ADE / FDE of the zero-shot HST forecaster (JRDB `jrdb_no_keypoints` ckpt-30, same as hst_forecast_store.py) on the STARS store, by person-robot distance.
The stored forecast starts at the episode end (no ground truth after it), so here the history ends at t_c = 2.0 s inside each ~5 s episode:
7 history samples at 3 Hz (0..2 s), future scored at k = 1..9 (+1/3 .. +3 s, the recorded rows interpolated to those times).
Distance = person-robot at t_c (the last observed frame). Reported: most-likely mode (what the forecast store uses), best of 6 modes, and a constant-velocity baseline (last 1 s).
Run: source stage2/env.sh; cd ../human-scene-transformer; CUDA_VISIBLE_DEVICES=1 PYTHONPATH=$PWD:../scand-hst/stage2 python ../scand-hst/stage2/hst_ade_distance.py"""
import json
from pathlib import Path
import numpy as np, gin, tensorflow as tf
WS = Path(__file__).resolve().parents[2]; DS = WS / "datasets/scand_stars_aligned"; CK = WS / "datasets/jrdb/hst_checkpoints"; CKD, CKN = "jrdb_no_keypoints", "ckpt-30"
H_HIST, H_FUT, DT, A, TC, KE = 6, 12, 1 / 3, 21, 2.0, 9; TT = H_HIST + 1 + H_FUT
for g in tf.config.list_physical_devices("GPU"): tf.config.experimental.set_memory_growth(g, True)
from human_scene_transformer.model import model as hst_model, model_params
gin.parse_config_files_and_bindings([str(CK / f"{CKD}_local/params/operative_config.gin")], None, skip_unknown=True)
model = hst_model.HumanTrajectorySceneTransformer(model_params.ModelParams())
z = np.load(DS / "v1_stage2/stage2_v1.npz"); pos, pv, rob, ts = z["pos"], z["person_valid"], z["robot"], z["t_s"].astype(np.float64); E_ = len(rob)
it = lambda t, x, q: np.stack([np.interp(q, t, x[:, c]) for c in range(2)], -1).astype(np.float32)
def build(i):
    t = ts[i]; hist_t = TC + np.arange(-H_HIST, 1) * DT; fut_t = TC + np.arange(1, H_FUT + 1) * DT
    p = np.full((A, TT, 2), np.nan, np.float32)
    for a in np.where(pv[i])[0]: p[a, :H_HIST + 1] = it(t, pos[i, a, :, :2], hist_t); p[a, H_HIST + 1:] = 0.0
    r = it(t, rob[i, :, :2], np.r_[hist_t, fut_t]); org = r[0].copy()
    k = np.where(t >= TC - 1.0)[0][0]; rc = it(t, rob[i, :, :2], [TC])[0]; v = (rc - rob[i, k, :2]) / max(TC - t[k], 1e-3); r[H_HIST + 1:] = rc + v * (fut_t - TC)[:, None]
    return p - org, np.concatenate([r - org, np.zeros((TT, 1), np.float32)], -1), org
def batch(ps, rs):
    b = len(ps); return {"agents/position": tf.constant(np.stack(ps)), "agents/keypoints": tf.fill([b, A, TT, 99], float("nan")), "agents/gaze": tf.fill([b, A, TT, 1], float("nan")), "robot/position": tf.constant(np.stack(rs))}
P0, R0, _ = build(0); model(batch([P0], [R0]), training=False)
tf.train.Checkpoint(model=model).restore(str(CK / "checkpoints" / CKD / "ckpts" / CKN)).assert_existing_objects_matched()
fut_t = TC + np.arange(1, KE + 1) * DT
rows = []   # (episode, slot, dist, ade_ml, fde_ml, ade_best, fde_best, ade_cv, fde_cv, ade2s_ml)
for s in range(0, E_, 32):
    idx = list(range(s, min(E_, s + 32))); built = [build(i) for i in idx]
    fp, _ = model(batch([b[0] for b in built], [b[1] for b in built]), training=False)
    lg = fp["mixture_logits"].numpy().reshape(len(idx), -1); md = fp["agents/position"].numpy()[:, :, H_HIST + 1:H_HIST + 1 + KE, :, :2]
    for j, i in enumerate(idx):
        t = ts[i]
        if t[-1] < fut_t[-1] - 1e-3: continue
        m = int(np.argmax(lg[j])); rc = it(t, rob[i, :, :2], [TC])[0]
        for a in np.where(pv[i])[0]:
            gt = it(t, pos[i, a, :, :2], fut_t); pr = md[j, a] + built[j][2]   # [KE, n, 2]
            e = np.linalg.norm(pr - gt[:, None], axis=-1)                     # [KE, n]
            pc = it(t, pos[i, a, :, :2], [TC])[0]; k1 = np.where(t >= TC - 1.0)[0][0]; vp = (pc - pos[i, a, k1, :2]) / max(TC - t[k1], 1e-3)
            ecv = np.linalg.norm(pc + vp * (fut_t - TC)[:, None] - gt, axis=-1)
            bm = int(np.argmin(e.mean(0)))
            rows.append((i, a, np.linalg.norm(pc - rc), e[:, m].mean(), e[-1, m], e[:, bm].mean(), e[-1, bm], ecv.mean(), ecv[-1], e[:6, m].mean()))
RA = np.array(rows); np.save(WS / "scand-hst/reports/hst_ade_distance_rows.npy", RA); R = RA[:, 2:]; d = R[:, 0]; print("people scored", len(R), "median dist", np.median(d))
edges = np.array([0, 2, 3, 4, 5, 6, 8, 100]); b = np.digitize(d, edges) - 1; names = [f"{edges[i]:g}-{edges[i+1]:g}" for i in range(6)] + ["8+"]
out = {"t_c": TC, "horizon_s": KE * DT, "bins": []}
hdr = "| distance | n | ADE@2s (ML) | ADE@3s (ML) | FDE@3s (ML) | ADE@3s best-of-6 | ADE@3s const-vel | FDE@3s const-vel |"; print(hdr); print("|" + "---|" * 8)
for i in list(range(7)) + [-1]:
    s = (b == i) if i >= 0 else np.ones(len(d), bool); nm = names[i] if i >= 0 else "all"
    md_ = np.median(R[s], 0) if s.any() else np.full(8, np.nan); mn = R[s].mean(0) if s.any() else np.full(8, np.nan)
    out["bins"].append({"bin": nm, "n": int(s.sum()), "mean": dict(zip(["dist", "ade_ml", "fde_ml", "ade_best", "fde_best", "ade_cv", "fde_cv", "ade2s_ml"], map(float, mn))),
                        "median": dict(zip(["dist", "ade_ml", "fde_ml", "ade_best", "fde_best", "ade_cv", "fde_cv", "ade2s_ml"], map(float, md_)))})
    print(f"| {nm} | {int(s.sum())} | {mn[7]:.2f} | {mn[1]:.2f} | {mn[2]:.2f} | {mn[3]:.2f} | {mn[5]:.2f} | {mn[6]:.2f} |")
json.dump(out, open(WS / "scand-hst/reports/hst_ade_distance.json", "w"), indent=1)
