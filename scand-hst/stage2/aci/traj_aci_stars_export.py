"""Trajectory-ACI forecasts on the STARS store (released STARS tracks, 3,052 episodes of ~5 s), same output format as traj_aci_export.py.
Forecast issued at row 9 (~2.31 s), the last row the STARS person->robot heuristic (rule-v2, rows 0-9) uses, so the label is known at issue time.
HST zero-shot (jrdb_no_keypoints ckpt-30), most likely mode, all people of the episode as agents; history 7 samples at 3 Hz ending at row 9.
Horizons 1, 2, 2.67 s (HST steps 3, 6, 8; 2.67 s is the longest the episodes allow); a horizon past the episode end is left unscored (NaN).
Time for the online replay = absolute row time from v1_match/episode_alignment.parquet. Split = the store's recording-grouped split.
Run: source stage2/env.sh; cd ../human-scene-transformer; CUDA_VISIBLE_DEVICES=1 PYTHONPATH=$PWD:../scand-hst/stage2 python ../scand-hst/stage2/aci/traj_aci_stars_export.py"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import os, sys
from pathlib import Path
import numpy as np, pandas as pd, gin, tensorflow as tf
WS = Path("/home/nail/Noel/social-nav"); DS = WS / "datasets/scand_stars_aligned"; CK = WS / "datasets/jrdb/hst_checkpoints"; CKD, CKN = "jrdb_no_keypoints", "ckpt-30"
sys.path.insert(0, str(WS / "scand-hst/stage2"))
from common import load_store, split_indices
from p2r_data import rule_v2
A, TT, DT = 21, 19, 1 / 3; HSTEP = [3, 6, 8]; HSEC = [1.0, 2.0, 8 / 3]
for g in tf.config.list_physical_devices("GPU"): tf.config.experimental.set_memory_growth(g, True)
from human_scene_transformer.model import model as hst_model, model_params
gin.parse_config_files_and_bindings([str(CK / f"{CKD}_local/params/operative_config.gin")], None, skip_unknown=True)
model = hst_model.HumanTrajectorySceneTransformer(model_params.ModelParams())
st = load_store(); sp = split_indices(st); pos, pv, rob, ts = st["pos"], st["person_valid"], st["robot"], st["t_s"].astype(np.float64); E_ = len(rob)
split = np.array([""] * E_, dtype=object)
for k, v in sp.items(): split[v] = k
rule = rule_v2(rob[:, None, :10, :2], pos[:, :, :10, :2]) & pv
al = pd.read_parquet(DS / "v1_match/episode_alignment.parquet").drop_duplicates("episode").set_index("episode")
def t_row9(ep):
    v = al["row_t_ns"].get(ep, None)
    if isinstance(v, str): import json; v = json.loads(v)   # stored as a JSON string
    v = np.atleast_1d(np.asarray(v, dtype=object)) if v is not None else np.array([])
    return int(v[9]) if len(v) > 9 else -1
it = lambda t, x, q: np.stack([np.interp(q, t, x[:, c]) for c in range(2)], -1).astype(np.float32)
def build(i):
    t = ts[i]; tc = t[9]; hist_t = tc + np.arange(-6, 1) * DT; fut_t = tc + np.arange(1, 13) * DT
    p = np.full((A, TT, 2), np.nan, np.float32)
    for a in np.where(pv[i])[0]:
        h = it(t, pos[i, a, :, :2], hist_t); h[hist_t < t[0] - 1e-6] = np.nan; p[a, :7] = h; p[a, 7:] = 0.0
    r = it(t, rob[i, :, :2], np.r_[hist_t, fut_t]); org = r[0].copy(); k1 = np.where(t >= tc - 1.0)[0][0]; v = (rob[i, 9, :2] - rob[i, k1, :2]) / max(tc - t[k1], 1e-3); r[7:] = rob[i, 9, :2] + v * (fut_t - tc)[:, None]
    return p - org, np.concatenate([r - org, np.zeros((TT, 1), np.float32)], -1), org
def batch(ps, rs):
    b = len(ps); return {"agents/position": tf.constant(np.stack(ps)), "agents/keypoints": tf.fill([b, A, TT, 99], float("nan")), "agents/gaze": tf.fill([b, A, TT, 1], float("nan")), "robot/position": tf.constant(np.stack(rs))}
P0, R0, _ = build(0); model(batch([P0], [R0]), training=False)
tf.train.Checkpoint(model=model).restore(str(CK / "checkpoints" / CKD / "ckpts" / CKN)).assert_existing_objects_matched()
out = {k: [] for k in ("rec", "track", "t_issue_ns", "split", "err", "dist", "avoid_rulev2", "episode_idx", "slot")}
for s in range(0, E_, 32):
    idx = list(range(s, min(E_, s + 32))); built = [build(i) for i in idx]
    fp, _ = model(batch([b[0] for b in built], [b[1] for b in built]), training=False)
    lg = fp["mixture_logits"].numpy().reshape(len(idx), -1); md = fp["agents/position"].numpy()[..., :2]
    for j, i in enumerate(idx):
        t = ts[i]; tc = t[9]; m = int(np.argmax(lg[j])); t0n = t_row9(st["episode"][i])
        for a in np.where(pv[i])[0]:
            e = []
            for hs, k in zip(HSEC, HSTEP):
                if tc + hs > t[-1] + 1e-6: e.append(np.nan); continue
                gt = it(t, pos[i, a, :, :2], [tc + hs])[0]; e.append(float(np.linalg.norm(md[j, a, 6 + k, m] + built[j][2] - gt)))
            out["rec"].append(int(st["recording"][i])); out["track"].append(i * 100 + int(a)); out["t_issue_ns"].append(int(t0n)); out["split"].append(split[i])
            out["err"].append(e); out["dist"].append(float(np.linalg.norm(pos[i, a, 9, :2] - rob[i, 9, :2]))); out["avoid_rulev2"].append(int(rule[i, a])); out["episode_idx"].append(i); out["slot"].append(int(a))
o = {k: np.array(v) for k, v in out.items()}; print("episodes without absolute time", int((o["t_issue_ns"] < 0).sum())); o["horizons_s"] = np.array(HSEC); o["split"] = o["split"].astype(str)
np.savez_compressed(DS / "v1_stage2/traj_aci_stars_forecasts.npz", **o)
e = o["err"]; print("people", len(e), "split", {k: int((o["split"] == k).sum()) for k in ("train", "dev", "test")}, "| scored per horizon", np.isfinite(e).sum(0), "| median err", np.round(np.nanmedian(e, 0), 3), "| avoid share", o["avoid_rulev2"].mean().round(3))
