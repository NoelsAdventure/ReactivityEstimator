"""Embed the SNS test windows with a frozen trained encoder (inference mode, posterior means). Output: sns_test/latents_<model>.npz with [muRobot | muHuman] per person.
Usage: STARS: source ~/venvs/scand-hst/bin/activate; python stage2/survey/sns_test_embed.py stars
       hybrid: source stage2/env.sh; python stage2/survey/sns_test_embed.py hybrid [--time physical|train_grid]"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(_SELF.parents[1]))
from common import OUT
SD, ST, HT = os.environ.get("SNS_DIR", "sns_test"), os.environ.get("STARS_TAG", "stars_release_m_s0"), os.environ.get("HYBRID_TAG", "hybrid_release_m_s0")
which = sys.argv[1]; tmode = sys.argv[sys.argv.index("--time") + 1] if "--time" in sys.argv else "physical"
z = np.load(OUT / SD / "sns_test_v1.npz"); store = {k: z[k] for k in z.files}
idx = np.arange(len(store["robot"]))
if tmode == "train_grid": store["t_s"] = np.tile(np.arange(20, dtype=np.float32) * 0.2569, (len(idx), 1))
if which == "stars":
    import torch
    sys.path.insert(0, str(_SELF.parents[3] / "stars/src"))
    import stars_run as S
    dev = torch.device("cuda:0"); m = S.build_model(dev); m.load_state_dict(torch.load(OUT / ST / "best.pt")); lat = S.latents(m, store, idx, dev)
    name = "stars"
else:
    import tensorflow as tf
    import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
    from ours.encoder.data import make_batch, scale
    import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
    from ours.encoder.model import HybridVAE
    m = HybridVAE(); tb = lambda i: {k: tf.constant(v) for k, v in make_batch(store, i, scale()).items()}
    m(tb(idx[:2]), training=False); m.load_weights(str(OUT / HT / "best.weights.h5"))
    out = []
    _, (mu, _, _) = m(tb(idx), training=False); mu = mu.numpy()
    for b, i in enumerate(idx):
        n = int(store["person_valid"][i].sum()); out.append(np.concatenate([np.repeat(mu[b, :1], n, 0), mu[b, 1:1 + n]], 1))
    lat = np.concatenate(out); name = "hybrid" + ("" if tmode == "physical" else "_traingrid")
np.save(OUT / SD / f"latents_{name}.npy", lat); print(name, lat.shape, "finite", bool(np.isfinite(lat).all()))
