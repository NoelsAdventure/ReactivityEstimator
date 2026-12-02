"""Our method: a person->robot "avoid" estimator.

  encoder/          Hybrid encoder ("Ours"): HST human backbone + robot context + STARS Gaussian decoder/loss (TensorFlow)
  train_encoder.py  label-free pretraining of the encoder, then frozen latents
  labels.py         heuristic label "Ours" = rule-v3 + veto (near pass OR head-on, unless vetoed by body facing / walking the robot's way)
  cues.py           visual cues: camera body/head yaw features appended to the latent
  estimator.py      the classifier on [latent | cues], trained on the rule-v3 + veto labels

See README.md in this folder. Importing `ours` puts the shared helpers (scand-hst/stage2 for the data stores, scand-hst/src for
Stage 1 tracks) on sys.path, so `from ours.labels import ...` works from any scand-hst script.
"""
import sys as _sys
from pathlib import Path as _Path

ROOT = _Path(__file__).resolve().parents[1]          # scand-hst/
for _p in (ROOT / "stage2", ROOT / "src"):
    if str(_p) not in _sys.path:
        _sys.path.append(str(_p))
