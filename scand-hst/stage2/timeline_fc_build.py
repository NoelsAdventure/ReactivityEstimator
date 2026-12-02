"""HST forecast for the timeline windows (cohort people, timeline_filled): same construction as hst_forecast_store.py but the windows can have unobserved rows.
Forecast input = rows with pos_valid only (interpolated inside the observed span, never extrapolated); a person with < 2 observed HST history samples gets no forecast (extension rows invalid).
Output: v1_stage2_fc/stage2a/timeline_filled/sns_test_v1.npz with T = 32 (20 window rows + 12 forecast rows at +1/3 s .. +4 s); robot rows = constant velocity over the window's last 1 s.
FC_DIR=<dir under v1_stage2/stage2a> (default timeline_filled; sns_native_all_filled = the 399 survey people).
Run: source stage2/env.sh; cd ../human-scene-transformer; CUDA_VISIBLE_DEVICES=2 PYTHONPATH=$PWD:../scand-hst/stage2 python ../scand-hst/stage2/timeline_fc_build.py"""
import os, shutil
from pathlib import Path
import numpy as np, gin, tensorflow as tf
WS = Path(__file__).resolve().parents[2]; DS = WS / "datasets/scand_stars_aligned"; FCD = os.environ.get("FC_DIR", "timeline_filled"); SRC = DS / "v1_stage2/stage2a" / FCD; DST = DS / "v1_stage2_fc/stage2a" / FCD; DST.mkdir(parents=True, exist_ok=True)
CK = WS / "datasets/jrdb/hst_checkpoints"; CKD, CKN = "jrdb_no_keypoints", "ckpt-30"; H_HIST, H_FUT, DT, A = 6, 12, 1 / 3, 21; TT = H_HIST + 1 + H_FUT; K = H_FUT
for g in tf.config.list_physical_devices("GPU"): tf.config.experimental.set_memory_growth(g, True)
from human_scene_transformer.model import model as hst_model, model_params
gin.parse_config_files_and_bindings([str(CK / f"{CKD}_local/params/operative_config.gin")], None, skip_unknown=True)
model = hst_model.HumanTrajectorySceneTransformer(model_params.ModelParams())
z = np.load(SRC / "sns_test_v1.npz"); st = {k: z[k] for k in z.files}; E_ = len(st["robot"]); pos, pvv, pv, rob, ts = st["pos"], st["pos_valid"], st["person_valid"], st["robot"], st["t_s"].astype(np.float64)
def build(i):
    t = ts[i]; tl = t[-1]; hist_t = tl + np.arange(-H_HIST, 1) * DT; fut_t = tl + np.arange(1, H_FUT + 1) * DT; allt = np.r_[hist_t, fut_t]
    p = np.full((A, TT, 2), np.nan, np.float32); ok = np.zeros(A, bool)
    for a in range(A):
        if not pv[i, a]: continue
        v = pvv[i, a]
        if v.sum() < 2: continue
        tv = t[v]; h = np.stack([np.interp(hist_t, tv, pos[i, a, v, c]) for c in range(2)], -1).astype(np.float32); h[(hist_t < tv[0] - 1e-6) | (hist_t > tv[-1] + 1e-6)] = np.nan
        if np.isfinite(h[:, 0]).sum() < 2: continue
        p[a, :H_HIST + 1] = h; p[a, H_HIST + 1:] = 0.0; ok[a] = True
    r = np.stack([np.interp(allt, t, rob[i, :, 0]), np.interp(allt, t, rob[i, :, 1])], -1).astype(np.float32); org = r[0].copy()
    k = np.where(t >= tl - 1.0)[0][0]; v_ = (rob[i, -1, :2] - rob[i, k, :2]) / max(tl - t[k], 1e-3); r[H_HIST + 1:] = rob[i, -1, :2] + v_ * (fut_t - tl)[:, None]
    return p - org, np.concatenate([r - org, np.zeros((TT, 1), np.float32)], -1), org, ok
def batch(ps, rs):
    b = len(ps); return {"agents/position": tf.constant(np.stack(ps)), "agents/keypoints": tf.fill([b, A, TT, 99], float("nan")), "agents/gaze": tf.fill([b, A, TT, 1], float("nan")), "robot/position": tf.constant(np.stack(rs))}
P0, R0, _, _ = build(0); model(batch([P0], [R0]), training=False)
tf.train.Checkpoint(model=model).restore(str(CK / "checkpoints" / CKD / "ckpts" / CKN)).assert_existing_objects_matched()
fc = np.full((E_, A, K, 2), np.nan, np.float32); okall = np.zeros((E_, A), bool)
for s in range(0, E_, 32):
    idx = list(range(s, min(E_, s + 32))); built = [build(i) for i in idx]
    fp, _ = model(batch([b[0] for b in built], [b[1] for b in built]), training=False); lg = fp["mixture_logits"].numpy().reshape(len(idx), -1); md = fp["agents/position"].numpy()[:, :, H_HIST + 1:, :, :2]
    for j, i in enumerate(idx):
        m = int(np.argmax(lg[j])); okall[i] = built[j][3]
        for a in np.where(built[j][3])[0]: fc[i, a] = md[j, a, :, m] + built[j][2]
print("people with forecast", int(okall.sum()), "of", int(pv.sum()))
# assemble T=32 (same rules as hst_forecast_assemble.py)
last = np.zeros((E_, A, 3), np.float32)
for i in range(E_):
    for a in np.where(okall[i])[0]:
        v = np.where(pvv[i, a])[0][-1]; last[i, a] = pos[i, a, v]
xy = np.concatenate([last[:, :, None, :2], fc], 2); d = np.diff(xy, axis=2); th = np.zeros((E_, A, K), np.float32); prev = np.nan_to_num(last[..., 2])
for k in range(K):
    okk = np.nan_to_num(np.linalg.norm(d[:, :, k], axis=-1)) >= 0.02; prev = np.where(okk, np.arctan2(d[:, :, k, 1], d[:, :, k, 0]), prev); th[:, :, k] = prev
ext = np.concatenate([fc, th[..., None]], -1); ext[~okall] = np.nan
tl = ts[:, -1:]; ft = tl + np.arange(1, K + 1)[None] / 3; rf = np.zeros((E_, K, 3))
for i in range(E_):
    k = np.where(ts[i] >= ts[i, -1] - 1.0)[0][0]; v_ = (rob[i, -1, :2] - rob[i, k, :2]) / max(ts[i, -1] - ts[i, k], 1e-3); rf[i, :, :2] = rob[i, -1, :2] + v_ * (ft[i] - ts[i, -1])[:, None]; rf[i, :, 2] = rob[i, -1, 2]
out = dict(st); out["pos"] = np.concatenate([pos, ext.astype(np.float32)], 2); out["pos_valid"] = np.concatenate([pvv, np.repeat(okall[:, :, None], K, 2)], 2)
out["robot"] = np.concatenate([rob, rf.astype(np.float32)], 1); out["t_s"] = np.concatenate([st["t_s"], ft.astype(np.float32)], 1); out["person_valid_fc"] = okall
np.savez_compressed(DST / "sns_test_v1.npz", **out)
for n in ("windows.csv", "people.csv", "cues.npz"):
    if (SRC / n).exists(): shutil.copy(SRC / n, DST / n)
print("saved", DST)
