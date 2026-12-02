"""Step 1 of trajectory ACI: export causal HST forecasts (most likely mode only) on the SCAND LiDAR-track windows.
Data: datasets/scand_stars_aligned/v1_mt/windows.npz (VoxelNeXt LiDAR tracks, odom frame, 10 observed + 20 future frames at 0.2 s, hop 1 s,
recording-level train/dev/test split). Only dev + test recordings are exported (dev = calibration/tuning, test = evaluation).
Forecast issued at the last observed frame (t_issue = t0 + 1.8 s). HST input: target + up to 5 observed neighbours, 7 history samples at 3 Hz
(t_issue - 2 s .. t_issue; samples before the first observed frame are NaN), robot history from odom (robot future = constant velocity, never read by
this checkpoint). Checkpoint = jrdb_no_keypoints ckpt-30 (same as the forecast store); mode = argmax of the scene-level mixture logits (no ground truth used).
Horizons 1, 2, 4 s = HST steps 3, 6, 12 = window frames 14, 19, 29 (exact). Distance = person-robot at t_issue.
Label (person->robot heuristic, rule-v2 in seconds): constant-velocity closest approach within 5.14 s < 1.75 m AND closing speed > 0.389 m/s, from the observed 1.8 s.
Run: source stage2/env.sh; cd ../human-scene-transformer; CUDA_VISIBLE_DEVICES=1 PYTHONPATH=$PWD:../scand-hst/stage2 python ../scand-hst/stage2/traj_aci_export.py"""
from pathlib import Path
import numpy as np, gin, tensorflow as tf
WS = Path(__file__).resolve().parents[2]; DS = WS / "datasets/scand_stars_aligned"; CK = WS / "datasets/jrdb/hst_checkpoints"; CKD, CKN = "jrdb_no_keypoints", "ckpt-30"
A, TT, DT = 21, 19, 1 / 3; HSTEP = [3, 6, 12]; HFRAME = [14, 19, 29]; HSEC = [1.0, 2.0, 4.0]; T_ISS = 1.8
for g in tf.config.list_physical_devices("GPU"): tf.config.experimental.set_memory_growth(g, True)
from human_scene_transformer.model import model as hst_model, model_params
gin.parse_config_files_and_bindings([str(CK / f"{CKD}_local/params/operative_config.gin")], None, skip_unknown=True)
model = hst_model.HumanTrajectorySceneTransformer(model_params.ModelParams())
z = np.load(DS / "v1_mt/windows.npz"); keep = np.where(np.isin(z["split"], ["dev", "test"]))[0]
rec, trk, t0, spl, tgt, nb = z["rec"][keep], z["track"][keep], z["t0_ns"][keep], z["split"][keep], z["target"][keep], z["nb_obs"][keep]; N = len(keep)
print("windows", N, "dev", int((spl == "dev").sum()), "test", int((spl == "test").sum()))
OD = {}
def odom(r):
    if r not in OD: OD[r] = np.load(DS / "v1_bulk" / f"rec{r}" / "odom.npz")["odom"]
    return OD[r]
obs_t = np.arange(10) * 0.2; hist_t = T_ISS + np.arange(-6, 1) * DT; fut_t = T_ISS + np.arange(1, 13) * DT
def interp_hist(xy):   # xy [10,2] observed at obs_t (may contain NaN rows for neighbours)
    ok = np.isfinite(xy[:, 0]); out = np.full((7, 2), np.nan, np.float32)
    if ok.sum() < 2: return out
    tv = obs_t[ok]; inside = (hist_t >= tv[0] - 1e-6) & (hist_t <= tv[-1] + 1e-6)
    for c in range(2): out[inside, c] = np.interp(hist_t[inside], tv, xy[ok, c])
    return out
def build(i):
    o = odom(int(rec[i])); tt = (o[:, 0] - t0[i]) * 1e-9
    ta = np.r_[hist_t, fut_t]; r = np.stack([np.interp(ta, tt, o[:, 1]), np.interp(ta, tt, o[:, 2])], -1).astype(np.float32)
    rnow = r[6].copy(); r1 = np.array([np.interp(T_ISS - 1.0, tt, o[:, 1]), np.interp(T_ISS - 1.0, tt, o[:, 2])]); r[7:] = rnow + (rnow - r1) * (fut_t - T_ISS)[:, None]
    org = r[0].copy(); p = np.full((A, TT, 2), np.nan, np.float32); p[0, :7] = interp_hist(tgt[i, :10]); p[0, 7:] = 0.0
    for k in range(nb.shape[1]):
        h = interp_hist(nb[i, k])
        if np.isfinite(h[:, 0]).sum() >= 2: p[1 + k, :7] = h; p[1 + k, 7:] = 0.0
    rob_obs = np.stack([np.interp(obs_t, tt, o[:, 1]), np.interp(obs_t, tt, o[:, 2])], -1)
    return p - org, np.concatenate([r - org, np.zeros((TT, 1), np.float32)], -1), org, rob_obs
def batch(ps, rs):
    b = len(ps); return {"agents/position": tf.constant(np.stack(ps)), "agents/keypoints": tf.fill([b, A, TT, 99], float("nan")), "agents/gaze": tf.fill([b, A, TT, 1], float("nan")), "robot/position": tf.constant(np.stack(rs))}
P0, R0, _, _ = build(0); model(batch([P0], [R0]), training=False)
tf.train.Checkpoint(model=model).restore(str(CK / "checkpoints" / CKD / "ckpts" / CKN)).assert_existing_objects_matched()
pred = np.zeros((N, 3, 2), np.float32); mode = np.zeros(N, np.int8); mprob = np.zeros(N, np.float32); dist = np.zeros(N, np.float32); lab = np.zeros(N, np.int8)
for s in range(0, N, 64):
    idx = list(range(s, min(N, s + 64))); built = [build(i) for i in idx]
    fp, _ = model(batch([b[0] for b in built], [b[1] for b in built]), training=False)
    lg = fp["mixture_logits"].numpy().reshape(len(idx), -1); md = fp["agents/position"].numpy()[:, 0, :, :, :2]
    for j, i in enumerate(idx):
        m = int(np.argmax(lg[j])); mode[i] = m; mprob[i] = float(tf.nn.softmax(lg[j]).numpy()[m])
        pred[i] = md[j, [6 + h for h in HSTEP], m] + built[j][2]
        rb = built[j][3]; ps = tgt[i, :10]; dist[i] = np.linalg.norm(ps[-1] - rb[-1])
        rv = (rb[-1] - rb[0]) / 1.8; pv = (ps[-1] - ps[0]) / 1.8; rel0 = ps[0] - rb[0]; relv = pv - rv
        tc = np.clip(-(rel0 @ relv) / (relv @ relv + 1e-9), 0, 5.14); cpa = np.linalg.norm(rel0 + relv * tc); closing = -(rel0 @ relv) / (np.linalg.norm(rel0) + 1e-9)
        lab[i] = int(cpa < 1.75 and closing > 0.389)
    if s % 6400 == 0: print(s, N, flush=True)
gt = tgt[:, HFRAME].astype(np.float32); err = np.linalg.norm(pred - gt, axis=-1)
t_iss = t0 + int(T_ISS * 1e9)
np.savez_compressed(DS / "v1_mt/traj_aci_forecasts.npz", rec=rec, track=trk, t_issue_ns=t_iss, split=spl, horizons_s=np.array(HSEC), pred=pred, gt=gt, err=err,
                    mode=mode, mode_prob_scene=mprob, dist=dist, avoid_rulev2=lab, person_now=tgt[:, 9].astype(np.float32))
print("saved; median err per horizon", np.round(np.median(err, 0), 3), "| avoid share", lab.mean().round(3), "| median dist", float(np.median(dist)))
