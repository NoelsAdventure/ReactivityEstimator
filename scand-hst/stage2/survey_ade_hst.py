"""HST (zero-shot JRDB jrdb_no_keypoints ckpt-30, most likely mode) ADE over 3 s on the survey ADE windows (survey_ade_prep.py). Person alone + robot history
(other people are not linked for every clip). Origin = robot at the first history sample (HST convention). Output adds ade_ml to survey_ade_windows.csv.
Run: source stage2/env.sh; cd ../human-scene-transformer; CUDA_VISIBLE_DEVICES=1 PYTHONPATH=$PWD:../scand-hst/stage2 python ../scand-hst/stage2/survey_ade_hst.py"""
from pathlib import Path
import numpy as np, pandas as pd, gin, tensorflow as tf
WS = Path(__file__).resolve().parents[2]; D = WS / "datasets/scand_stars_aligned/v1_stage2/timeline"; CK = WS / "datasets/jrdb/hst_checkpoints"; CKD, CKN = "jrdb_no_keypoints", "ckpt-30"
A, TT = 21, 19
for g in tf.config.list_physical_devices("GPU"): tf.config.experimental.set_memory_growth(g, True)
from human_scene_transformer.model import model as hst_model, model_params
gin.parse_config_files_and_bindings([str(CK / f"{CKD}_local/params/operative_config.gin")], None, skip_unknown=True)
model = hst_model.HumanTrajectorySceneTransformer(model_params.ModelParams())
z = np.load(D / "survey_ade_windows.npz"); m = pd.read_csv(D / "survey_ade_windows.csv"); N = len(m)
def build(i):
    r = np.zeros((TT, 2), np.float32); r[:16] = z["robot"][i]; v = (z["robot"][i, 6] - z["robot"][i, 3]); r[7:] = z["robot"][i, 6] + v * np.arange(1, 13)[:, None] / 3
    org = r[0].copy(); p = np.full((A, TT, 2), np.nan, np.float32); p[0, :7] = z["hist"][i]; p[0, 7:] = 0.0
    return p - org, np.concatenate([r - org, np.zeros((TT, 1), np.float32)], -1), org
def batch(ps, rs):
    b = len(ps); return {"agents/position": tf.constant(np.stack(ps)), "agents/keypoints": tf.fill([b, A, TT, 99], float("nan")), "agents/gaze": tf.fill([b, A, TT, 1], float("nan")), "robot/position": tf.constant(np.stack(rs))}
P0, R0, _ = build(0); model(batch([P0], [R0]), training=False)
tf.train.Checkpoint(model=model).restore(str(CK / "checkpoints" / CKD / "ckpts" / CKN)).assert_existing_objects_matched()
built = [build(i) for i in range(N)]; fp, _ = model(batch([b[0] for b in built], [b[1] for b in built]), training=False)
lg = fp["mixture_logits"].numpy().reshape(N, -1); md = fp["agents/position"].numpy()[:, 0, 7:16, :, :2]
ade = np.array([np.linalg.norm(md[i, :, int(np.argmax(lg[i]))] + built[i][2] - z["fut"][i], axis=-1).mean() for i in range(N)])
m["ade_ml"] = ade; m.to_csv(D / "survey_ade_windows.csv", index=False)
print("ADE ML mean avoid", ade[m.y == 1].mean(), "not", ade[m.y == 0].mean())
