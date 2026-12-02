"""Mode spread of the store's HST forecast (input for the per-person ACI radius). Identical inputs/checkpoint to hst_forecast_store.py (code copied
up to the forecast loop); re-derives the most likely mode and checks it equals forecast_raw.npz, then saves per person and horizon the
probability-weighted RMS distance of the HST modes from their mean (m) -> v1_stage2_fc/forecast_spread.npz (spread [E,21,12], mode_prob [E,21]).
Writes nothing else. Run: source stage2/env.sh; cd ../human-scene-transformer; CUDA_VISIBLE_DEVICES=1 PYTHONPATH=$PWD:../scand-hst/stage2 python ../scand-hst/stage2/hst_store_spread.py"""
import os, sys, shutil
from pathlib import Path
import numpy as np, gin, tensorflow as tf

WS = Path(__file__).resolve().parents[2]; DS = WS / "datasets/scand_stars_aligned"; SRC = DS / "v1_stage2"; DST = DS / "v1_stage2_fc"
CK = WS / "datasets/jrdb/hst_checkpoints"; CKD = "jrdb_no_keypoints"; CKN = "ckpt-30"
H_HIST, H_FUT, DT = 6, 12, 1 / 3
A = 21
for g in tf.config.list_physical_devices("GPU"): tf.config.experimental.set_memory_growth(g, True)
from human_scene_transformer.model import model as hst_model, model_params
ck = CK / "checkpoints" / CKD; cfg = CK / f"{CKD}_local" / "params" / "operative_config.gin"
gin.parse_config_files_and_bindings([str(cfg)], None, skip_unknown=True)
model = hst_model.HumanTrajectorySceneTransformer(model_params.ModelParams())

z = np.load(SRC / "stage2_v1.npz"); st = {k: z[k] for k in z.files}
E_ = len(st["episode"]); T0 = 20; TT = H_HIST + 1 + H_FUT
pos, pv, rob, ts, per = st["pos"], st["person_valid"], st["robot"], st["t_s"], st["person_valid"]

def interp(t, xy, tq):
    return np.stack([np.interp(tq, t, xy[:, c]) for c in range(2)], -1).astype(np.float32)

def build(i, fut_zero=True):
    t = ts[i].astype(np.float64); tl = t[-1]
    hist_t = tl + (np.arange(-H_HIST, 1)) * DT; fut_t = tl + (np.arange(1, H_FUT + 1)) * DT; allt = np.r_[hist_t, fut_t]
    p = np.full((A, TT, 2), np.nan, np.float32)
    for a in range(A):
        if not pv[i, a]: continue
        h = interp(t, pos[i, a, :, :2], hist_t); p[a, :H_HIST + 1] = h
        p[a, H_HIST + 1:] = 0.0 if fut_zero else np.nan   # hidden slots (flag the person as one to predict)
    r = np.stack([np.interp(allt, t, rob[i, :, 0]), np.interp(allt, t, rob[i, :, 1])], -1).astype(np.float32)   # robot's own future here is NOT read by this checkpoint, but set it to the CV extrapolation anyway
    org = r[0].copy(); k = np.where(t >= tl - 1.0)[0][0]; v = (rob[i, -1, :2] - rob[i, k, :2]) / max(t[-1] - t[k], 1e-3)
    r[H_HIST + 1:] = rob[i, -1, :2] + v * (fut_t - tl)[:, None]
    p = p - org; rr = np.concatenate([r - org, np.zeros((TT, 1), np.float32)], -1)
    return p, rr, org, v

def batch(ps, rs):
    b = len(ps)
    return {"agents/position": tf.constant(np.stack(ps)), "agents/keypoints": tf.fill([b, A, TT, 99], float("nan")),
            "agents/gaze": tf.fill([b, A, TT, 1], float("nan")), "robot/position": tf.constant(np.stack(rs))}

P0, R0, _, _ = build(0)
model(batch([P0], [R0]), training=False)
tf.train.Checkpoint(model=model).restore(str(ck / "ckpts" / CKN)).assert_existing_objects_matched()

def fc(ps, rs):
    fp, _ = model(batch(ps, rs), training=False)
    lg = fp["mixture_logits"].numpy(); md = fp["agents/position"].numpy()[:, :, H_HIST + 1:, :, :2]   # [b,A,12,n,2]
    return md, lg

# test 1 (shapes) and 2 (hidden futures must not matter)
md, lg = fc([P0], [R0]); print("modes", md.shape, "logits", lg.shape)
p2 = P0.copy(); p2[:, H_HIST + 1:][~np.isnan(p2[:, H_HIST + 1:])] = 7.0
md2, _ = fc([p2], [R0]); real = np.where(pv[0])[0]
print("max |forecast change| when hidden future 0 -> 7 m:", float(np.nanmax(np.abs(md2[0, real] - md[0, real]))))

ref = np.load(DST / "forecast_raw.npz")["fcst"]
spread = np.full((E_, A, H_FUT), np.nan, np.float32); mprob = np.full((E_, A), np.nan, np.float32); fc_chk = np.full((E_, A, H_FUT, 2), np.nan, np.float32)
BS = 32
for s in range(0, E_, BS):
    idx = range(s, min(E_, s + BS)); built = [build(i) for i in idx]
    md, lg = fc([b[0] for b in built], [b[1] for b in built])
    for j, i in enumerate(idx):
        lgj = lg[j]
        for a in np.where(pv[i])[0]:
            l2 = lgj.reshape(-1, lgj.shape[-1]); la = l2[a] if l2.shape[0] > 1 else l2[0]; w = np.exp(la - la.max()); w /= w.sum(); m = int(np.argmax(la))
            fc_chk[i, a] = md[j, a, :, m] + built[j][2]; mprob[i, a] = w[m]
            mu = (md[j, a] * w[None, :, None]).sum(1, keepdims=True); spread[i, a] = np.sqrt((((md[j, a] - mu) ** 2).sum(-1) * w[None]).sum(1))
    if s % 640 == 0: print(s, E_, flush=True)
dmax = float(np.nanmax(np.abs(fc_chk - ref))); print("max |re-derived - saved most-likely forecast| (m):", dmax)
assert dmax < 1e-3, "store forecast not reproduced"
np.savez_compressed(DST / "forecast_spread.npz", spread=spread, mode_prob=mprob)
print("saved; median spread per horizon", np.round(np.nanmedian(spread[pv], 0), 3))
