"""Every external location the pipeline needs, in one place. Defaults follow the repo layout; each can be overridden by an environment variable.

  SOCIALNAV_ROOT   workspace root (the repo checkout: contains scand-hst/, datasets/)          default: two levels above scand-hst/src
  SOCIALNAV_DATA   datasets folder (raw downloads + derived data)                               default: $SOCIALNAV_ROOT/datasets
  SCAND_MODELS     third-party weights (reproduce/download_weights.sh puts them here)          default: scand-hst/models
  PHALP_DIR        PHALP clone's package folder (phalp/), for the ViTDet-H detector config     default: scand-hst/third_party/PHALP/phalp
  FOURDHUMANS_DIR  4D-Humans clone (HMR 2.0 code; put it on PYTHONPATH)                          default: scand-hst/third_party/4D-Humans
  HST_CKPT_DIR     Human Scene Transformer JRDB checkpoints                                     default: $SOCIALNAV_DATA/jrdb/hst_checkpoints
"""
import os
from pathlib import Path

_SCAND_HST = Path(__file__).resolve().parents[2]
WS = Path(os.environ.get("SOCIALNAV_ROOT", _SCAND_HST.parent))
DATA = Path(os.environ.get("SOCIALNAV_DATA", WS / "datasets"))
DERIVED = DATA / "scand_stars_aligned"
SCAND_HST = _SCAND_HST
REPORTS = _SCAND_HST / "reports"
MODELS = Path(os.environ.get("SCAND_MODELS", _SCAND_HST / "models"))
THIRD_PARTY = _SCAND_HST / "third_party"
PHALP = Path(os.environ.get("PHALP_DIR", THIRD_PARTY / "PHALP" / "phalp"))
FOURDHUMANS = Path(os.environ.get("FOURDHUMANS_DIR", THIRD_PARTY / "4D-Humans"))
HST_CKPT = Path(os.environ.get("HST_CKPT_DIR", DATA / "jrdb" / "hst_checkpoints"))
YOLO12M = MODELS / "yolo12m.pt"
