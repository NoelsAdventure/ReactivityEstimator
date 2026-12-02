"""Zero-shot HST (released JRDB checkpoint) on the SCAND ViTDet-H + HMR2 camera-track test windows.

Same 3,322 test windows as the Multi-Transmotion (MT) evaluation (v1_mt_vit/windows.npz, split == 'test').
HST wants 3 Hz, 7 history samples (-2 s .. 0, current included) and 12 future samples (to +4 s). The MT windows are
5 fps with 10 observed frames (1.8 s span) and 20 future frames, so each window is linearly resampled onto the HST grid
(anchored at the last observed frame). The HST sample at -2.0 s lies before the first observed frame: left NaN
(missing observation, in-distribution for HST because training pads the start of the history).

Model: position-only checkpoint (`jrdb_no_keypoints`; keypoint/gaze/robot features are never read by its encoder).
Frame: positions shifted so the robot's odom position at the window start is the origin (HST's convention, window
start = first HST sample). `--centre target` shifts to the target's last observed position instead (sensitivity).
Only the target's future is scored: neighbours contribute history only (future NaN -> should_predict false).

Metrics (metres, oracle where marked): minADE6 (min over modes of mean error over 12 steps), minFDE6 (min over modes
of the error at +4 s, independent mins like MT), MLADE (most-likely mode), mean-of-modes ADE, probability-weighted
mean ADE, constant velocity (last 0.8 s of observation, MT protocol) on the same grid. Per window first, then mean over
windows; CIs resample recordings (2000 draws). Errors at +1/2/3/4 s are best-mode errors at that step.

Run (env: source scand-hst/stage2/env.sh; needs open3d, tensorflow-graphics in the venv):
  cd human-scene-transformer && PYTHONPATH=$PWD:../scand-hst/src python -m scand_hst.hst_zero_shot.eval_hst_scand
"""
import argparse
import json
from pathlib import Path

import gin
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
DS = ROOT / "datasets" / "scand_stars_aligned"
WIN = DS / "v1_mt_vit" / "windows.npz"
BULK = DS / "v1_bulk"
CK = ROOT / "datasets" / "jrdb" / "hst_checkpoints"
OUT = DS / "v1_hst_zero_shot"

DT_SRC, OBS_F = 0.2, 10
T_LAST = (OBS_F - 1) * DT_SRC  # 1.8 s: last observed frame
H_HIST, H_FUT, DT_H = 6, 12, 1.0 / 3.0
HIST_T = T_LAST + (np.arange(-H_HIST, 1)) * DT_H  # 7 samples, -2 s .. 0 rel. to the last observed frame
FUT_T = T_LAST + (np.arange(1, H_FUT + 1)) * DT_H  # 12 samples, +1/3 .. +4 s
STEP_T = np.arange(30) * DT_SRC
OBS_END = T_LAST + 1e-6


def resample(xy, times):
    """xy [n,2] on the 0.2 s grid -> [len(times),2]; outside the span -> NaN (never extrapolated)."""
    out = np.stack([np.interp(times, STEP_T[: len(xy)], xy[:, c]) for c in range(2)], -1)
    out[(times < -1e-6) | (times > STEP_T[len(xy) - 1] + 1e-6)] = np.nan
    return out.astype(np.float32)


def build_inputs(w, idx, centre):
    odom = {}
    A = 1 + w["nb_obs"].shape[1]
    T = H_HIST + 1 + H_FUT
    pos = np.full((len(idx), A, T, 2), np.nan, np.float32)
    rob = np.zeros((len(idx), T, 3), np.float32)
    gt = np.zeros((len(idx), H_FUT, 2), np.float32)
    cv = np.zeros((len(idx), H_FUT, 2), np.float32)
    org = np.zeros((len(idx), 2), np.float32)
    for n, j in enumerate(idx):
        r = int(w["rec"][j])
        if r not in odom:
            odom[r] = np.load(BULK / f"rec{r}" / "odom.npz")["odom"]
        o = odom[r]
        t0 = float(w["t0_ns"][j])
        tgt = w["target"][j]  # [30,2], observed 0..9, future 10..29
        times = np.r_[HIST_T, FUT_T]
        ts = t0 + (times - T_LAST + T_LAST) * 1e9  # absolute time of each HST sample (t0 = first observed frame)
        rx = np.interp(ts, o[:, 0], o[:, 1]); ry = np.interp(ts, o[:, 0], o[:, 2])
        origin = np.array([rx[0], ry[0]]) if centre == "robot" else tgt[OBS_F - 1]
        org[n] = origin
        rob[n, :, 0], rob[n, :, 1] = rx - origin[0], ry - origin[1]
        full = resample(tgt, times)
        pos[n, 0] = full - origin
        gt[n] = full[H_HIST + 1:] - origin
        for q in range(w["nb_obs"].shape[1]):
            nb = w["nb_obs"][j, q]  # [10,2] observed frames only
            if np.isnan(nb).any():
                continue
            hist = resample(nb, HIST_T)
            pos[n, 1 + q, : H_HIST + 1] = hist - origin
        # constant velocity, MT protocol: v = (p[9]-p[5]) / (4*0.2 s)
        v = (tgt[OBS_F - 1] - tgt[OBS_F - 5]) / (4 * DT_SRC)
        cv[n] = tgt[OBS_F - 1] + v * (FUT_T - T_LAST)[:, None] - origin
    return pos, rob, gt, cv, org


def run(a):
    import tensorflow as tf
    from human_scene_transformer.model import model as hst_model
    from human_scene_transformer.model import model_params

    ck = CK / "checkpoints" / a.ckpt_dir
    cfg = CK / f"{a.ckpt_dir}_local" / "params" / "operative_config.gin"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    if not cfg.exists():
        cfg.write_text((ck / "params" / "operative_config.gin").read_text())
    gin.parse_config_files_and_bindings([str(cfg)], None, skip_unknown=True)
    p = model_params.ModelParams()
    model = hst_model.HumanTrajectorySceneTransformer(p)

    w = np.load(WIN)
    idx = np.where(w["split"] == "test")[0]
    if a.limit:
        idx = idx[: a.limit]
    pos, rob, gt, cv, org = build_inputs(w, idx, a.centre)
    A, T = pos.shape[1], pos.shape[2]

    def batch(sl):
        b = len(range(*sl.indices(len(idx))))
        return {
            "agents/position": tf.constant(pos[sl]),
            "agents/keypoints": tf.fill([b, A, T, 99], float("nan")),
            "agents/gaze": tf.fill([b, A, T, 1], float("nan")),
            "robot/position": tf.constant(rob[sl]),
        }

    _, _ = model(batch(slice(0, 1)), training=False)
    tf.train.Checkpoint(model=model).restore(str(ck / "ckpts" / a.ckpt)).assert_existing_objects_matched()

    modes, logits = [], []
    for s in range(0, len(idx), a.bs):
        sl = slice(s, s + a.bs)
        fp, ob = model(batch(sl), training=False)
        modes.append(fp["agents/position"].numpy()[:, 0, H_HIST + 1:, :, :2])  # [b,12,n,2]
        logits.append(fp["mixture_logits"].numpy().reshape(len(range(*sl.indices(len(idx)))), -1))
    modes = np.concatenate(modes)  # [N,12,n,2]
    logits = np.concatenate(logits)
    return w, idx, modes, logits, gt, cv


def metrics(modes, logits, gt, cv):
    err = np.linalg.norm(modes - gt[:, :, None, :], axis=-1)  # [N,12,n]
    ade_m = err.mean(1)  # [N,n]
    fde_m = err[:, -1]
    prob = np.exp(logits - logits.max(-1, keepdims=True)); prob /= prob.sum(-1, keepdims=True)
    ml = logits.argmax(-1)
    mean_pred = modes.mean(2)
    wmean_pred = (modes * prob[:, None, :, None]).sum(2)
    cv_err = np.linalg.norm(cv - gt, axis=-1)
    out = {
        "minADE": ade_m.min(1), "minFDE": fde_m.min(1),
        "MLADE": ade_m[np.arange(len(ml)), ml], "MLFDE": fde_m[np.arange(len(ml)), ml],
        # expected error of picking one mode uniformly at random / by sampling from the predicted mode probabilities
        "randmode_ADE": ade_m.mean(1), "randmode_FDE": fde_m.mean(1),
        "probsample_ADE": (ade_m * prob).sum(1), "probsample_FDE": (fde_m * prob).sum(1),
        "meanmodes_ADE": np.linalg.norm(mean_pred - gt, axis=-1).mean(1),
        "meanmodes_FDE": np.linalg.norm(mean_pred - gt, axis=-1)[:, -1],
        "probmean_ADE": np.linalg.norm(wmean_pred - gt, axis=-1).mean(1),
        "probmean_FDE": np.linalg.norm(wmean_pred - gt, axis=-1)[:, -1],
        "CV_ADE": cv_err.mean(1), "CV_FDE": cv_err[:, -1],
    }
    for k, s in zip((1, 2, 3, 4), (2, 5, 8, 11)):
        out[f"best_err_{k}s"] = err[:, s].min(1)
        out[f"cv_err_{k}s"] = cv_err[:, s]
    return out


def boot(vals, rec, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    recs = np.unique(rec)
    per = {r: vals[rec == r] for r in recs}
    m = []
    for _ in range(n):
        pick = rng.choice(recs, len(recs))
        m.append(np.concatenate([per[r] for r in pick]).mean())
    return float(vals.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="jrdb_no_keypoints")
    ap.add_argument("--ckpt", default="ckpt-30")
    ap.add_argument("--centre", choices=["robot", "target"], default="robot")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    w, idx, modes, logits, gt, cv = run(a)
    m = metrics(modes, logits, gt, cv)
    rec = w["rec"][idx]
    summ = {k: dict(zip(("mean", "lo", "hi"), boot(v, rec))) for k, v in m.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"{a.ckpt_dir}_{a.centre}{a.tag}"
    np.savez_compressed(OUT / f"per_window_{tag}.npz", idx=idx, rec=rec, **m)
    (OUT / f"summary_{tag}.json").write_text(json.dumps(dict(args=vars(a), n_windows=int(len(idx)), n_recordings=int(len(set(rec))), metrics=summ), indent=1))
    print(f"{tag}: {len(idx)} windows, {len(set(rec))} recordings")
    for k, v in summ.items():
        print(f"  {k:16s} {v['mean']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]")


if __name__ == "__main__":
    main()
