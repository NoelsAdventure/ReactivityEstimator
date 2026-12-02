"""Radius stream step 2: zero-shot HST forecasts (most likely mode only) on the camera+HMR2 windows of camhmr_windows.py, all 12 horizons k/3 s.
Same checkpoint and conventions as the forecast store (hst_forecast_store.py) and traj_aci_export.py: jrdb_no_keypoints ckpt-30, position only;
target + up to 5 neighbours, 7 history samples at 3 Hz, origin = robot at the first history sample; hidden future slots = 0; robot future =
constant velocity from its last 1 s (never read by this checkpoint); mode = argmax of the scene-level mixture logits (no ground truth used).
Error = distance between the predicted and the tracked position at each horizon; NaN where the track has no target (never counted as covered).
Output: v1_stage2/camhmr_aci/forecasts.npz (rec, track, t_issue_ns, split, horizons_s, pred, gt, err, dist, mode, mode_prob_scene, spread = probability-weighted
RMS distance of the HST modes from their mean per horizon (m), hist = the 7 history samples).
Run: source stage2/env.sh; cd ../human-scene-transformer; CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD:../scand-hst/stage2 python ../scand-hst/stage2/camhmr_hst_export.py"""
from pathlib import Path
import numpy as np, gin, tensorflow as tf
WS = Path(__file__).resolve().parents[2]; D = WS / "datasets/scand_stars_aligned/v1_stage2/camhmr_aci"; CK = WS / "datasets/jrdb/hst_checkpoints"; CKD, CKN = "jrdb_no_keypoints", "ckpt-30"
A, TT, DT = 21, 19, 1 / 3; FUT = np.arange(1, 13) * DT
for g in tf.config.list_physical_devices("GPU"): tf.config.experimental.set_memory_growth(g, True)
from human_scene_transformer.model import model as hst_model, model_params
gin.parse_config_files_and_bindings([str(CK / f"{CKD}_local/params/operative_config.gin")], None, skip_unknown=True)
model = hst_model.HumanTrajectorySceneTransformer(model_params.ModelParams())
z = np.load(D / "windows.npz"); N = len(z["rec"]); hist, nb, rh, rnow, rv = z["hist"], z["nb"], z["rob_hist"], z["rob_now"], z["rob_v"]
print("windows", N, flush=True)


def build(i):
    r = np.zeros((TT, 2), np.float32); r[:7] = rh[i]; r[7:] = rnow[i] + rv[i] * FUT[:, None]
    org = r[0].copy(); p = np.full((A, TT, 2), np.nan, np.float32); p[0, :7] = hist[i]; p[0, 7:] = 0.0
    for k in range(nb.shape[1]):
        if np.isfinite(nb[i, k, :, 0]).sum() >= 2: p[1 + k, :7] = nb[i, k]; p[1 + k, 7:] = 0.0
    return p - org, np.concatenate([r - org, np.zeros((TT, 1), np.float32)], -1), org


def batch(ps, rs):
    b = len(ps); return {"agents/position": tf.constant(np.stack(ps)), "agents/keypoints": tf.fill([b, A, TT, 99], float("nan")), "agents/gaze": tf.fill([b, A, TT, 1], float("nan")), "robot/position": tf.constant(np.stack(rs))}


P0, R0, _ = build(0); model(batch([P0], [R0]), training=False)
tf.train.Checkpoint(model=model).restore(str(CK / "checkpoints" / CKD / "ckpts" / CKN)).assert_existing_objects_matched()
pred = np.zeros((N, 12, 2), np.float32); spread = np.zeros((N, 12), np.float32); mode = np.zeros(N, np.int8); mprob = np.zeros(N, np.float32)
for s in range(0, N, 128):
    idx = list(range(s, min(N, s + 128))); built = [build(i) for i in idx]
    fp, _ = model(batch([b[0] for b in built], [b[1] for b in built]), training=False)
    lg = fp["mixture_logits"].numpy().reshape(len(idx), -1); md = fp["agents/position"].numpy()[:, 0, :, :, :2]; sm = tf.nn.softmax(lg).numpy()
    for j, i in enumerate(idx):
        m = int(np.argmax(lg[j])); mode[i] = m; mprob[i] = sm[j, m]; pred[i] = md[j, 7:, m] + built[j][2]
        w = sm[j][None, :, None]; mu_ = (md[j, 7:] * w).sum(1, keepdims=True); spread[i] = np.sqrt((((md[j, 7:] - mu_) ** 2).sum(-1) * sm[j][None]).sum(1))   # probability-weighted RMS distance of the modes from their mean, per horizon
    if s % 12800 == 0: print(s, N, flush=True)
gt = z["gt"].astype(np.float32); err = np.linalg.norm(pred - gt, axis=-1)
np.savez_compressed(D / "forecasts.npz", rec=z["rec"], track=z["track"], t_issue_ns=z["t_issue_ns"], split=z["split"], horizons_s=FUT, pred=pred, gt=gt, err=err,
                    dist=z["dist"], mode=mode, mode_prob_scene=mprob, spread=spread, hist=z["hist"])
print("saved; median err per horizon", np.round(np.nanmedian(err, 0), 3), "| scored per horizon", np.isfinite(err).sum(0))
