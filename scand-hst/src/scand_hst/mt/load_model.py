"""Load the official Multi-Transmotion checkpoints (strict) from the third_party clone.

Two model classes exist upstream with identical parameter names/shapes:
  pretrain/model.py  - full 81-token model (trajectory + boxes + 3D/2D pose); general pretrained ckpt
  ft_NBA/model.py    - trajectory-token-only forward; used for the NBA fine-tuned ckpt
Both state dicts are loaded with strict=True so missing/unexpected keys raise.
"""
import importlib.util
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
REPO = ROOT / "third_party" / "multi-transmotion"
CKPT_DIR = ROOT / "models" / "mt_ckpt" / "release" / "checkpoints"
CKPTS = {"pretrain": "final_pre_train_ckpt.pth.tar", "ft_nba": "FT_NBA_ckpt.pth.tar"}
CLASS_SRC = {"pretrain": "pretrain/model.py", "ft_nba": "ft_NBA/model.py"}


def _import(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load(which: str = "pretrain", device: str = "cuda:0", ckpt: str = None):
    """Return (model.eval(), config). `which` picks the model class (and default weights); `ckpt` (a CKPTS key) picks other
    weights for that class, e.g. load("ft_nba", ckpt="pretrain") = trajectory-only class initialised from the general
    pretrained checkpoint. Weights loaded with weights_only=True, strict=True."""
    ck = torch.load(CKPT_DIR / CKPTS[ckpt or which], map_location="cpu", weights_only=True)
    cfg = ck["config"]
    m = cfg["MODEL"]
    assert (cfg["TRAIN"]["input_track_size"], cfg["TRAIN"]["output_track_size"]) == (10, 20)
    mod = _import(f"mt_model_{which}", CLASS_SRC[which])
    model = mod.TransMotion(
        nhid=m["dim_hidden"], nhead=m["num_heads"], dim_feedfwd=m["dim_feedforward"],
        nlayers_local=m["num_layers_local"], nlayers_global=m["num_layers_global"],
        output_scale=m["output_scale"], obs_and_pred=30, num_tokens=m["token_num"],
        device=device,
    ).to(device).float()
    sd = {k.replace("module.", "", 1): v for k, v in ck["model"].items()}
    res = model.load_state_dict(sd, strict=True)  # raises on any mismatch
    model.eval()
    info = {"which": which, "epoch": ck["epoch"], "missing": list(res.missing_keys),
            "unexpected": list(res.unexpected_keys), "n_params": sum(p.numel() for p in model.parameters()),
            "dim": m["dim_hidden"], "local_layers": m["num_layers_local"], "global_layers": m["num_layers_global"]}
    return model, cfg, info
