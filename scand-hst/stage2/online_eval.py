"""Online (prefix) evaluation on ALL 399 annotated survey people. The 2A hybrid (pretrained on released trajectories, label-free) embeds windows in which only the first k raw steps exist, for people AND the robot; the probe is the usual
STARS-label probe fitted on the training latents (online_score.py, PyTorch env). A person is scored at prefix k once they have at least one observed row. Metric F1_3 and accuracy against q_robot_action, clip bootstrap. No retraining: this measures how a model trained on complete
windows copes with short prefixes. Step 1 of 2 (TensorFlow): saves the prefix latents. Usage: source stage2/env.sh; S2_STORE=v1_stage2/stage2_v1.npz S2_OUT=v1_stage2/stage2a CUDA_VISIBLE_DEVICES=0 python stage2/online_eval.py [run_tag]"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, tensorflow as tf
sys.path.insert(0, str(Path(__file__).parent))
from common import OUT
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
from ours.encoder.data import make_batch, scale
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
from ours.encoder.model import HybridVAE
from sns_native_all import prefix_mask

for g in tf.config.list_physical_devices("GPU"): tf.config.experimental.set_memory_growth(g, True)
run = sys.argv[1] if len(sys.argv) > 1 else "hybrid_release_m_s0"; D = OUT / "sns_native_all"; z = np.load(D / "sns_test_v1.npz"); st = {k: z[k] for k in z.files}; meta = pd.read_csv(D / "people.csv"); y = meta.label.values; s = scale()
model = HybridVAE(); tb = lambda d, idx: {k: tf.constant(v) for k, v in make_batch(d, idx, s).items()}; model(tb(st, np.arange(2)), training=False); model.load_weights(str(OUT / run / "best.weights.h5"))
out = {}
for k in (1, 2, 3, 4, 6, 8, 10):
    d = prefix_mask(st, k); X = np.zeros((len(meta), 256), np.float32); seen = np.zeros(len(meta), bool)
    for b0 in range(0, len(st["robot"]), 16):
        idx = np.arange(b0, min(b0 + 16, len(st["robot"]))); _, (mu, _, nv) = model(tb(d, idx), training=False); mu = mu.numpy(); A = mu.shape[1] - 1
        for r in np.where(meta.episode.isin(idx))[0]:
            e, sl = int(meta.episode[r]), int(meta.slot[r]); bb = e - b0
            if sl < A: X[r] = np.concatenate([mu[bb, 0], mu[bb, 1 + sl]]); seen[r] = bool(d["pos_valid"][e, sl].any())
    out[f"X{k}"], out[f"seen{k}"] = X, seen; print("prefix", k, "people with an observed row:", int(seen.sum()), flush=True)
np.savez_compressed(D / f"online_latents_{run}.npz", **out)
