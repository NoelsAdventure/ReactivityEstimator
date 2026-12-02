"""Time-scale test: same people, same end time (clip end), raw step spacing 0.2569 s (survey, 2.3 s window) vs 0.5 s (4.6 s window, ~0.24 s per row like STARS training). Rule-label probe (P3), mean over 3 encoder seeds x 3 heads. Common people only. Usage as p2r_improve.py"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(_SELF.parents[1])); os.environ["SNS_DIR"] = "sns_native_all_filled"
import all399_eval as A
from common import OUT
D = Path(os.environ.get("D", OUT)); pp = pd.read_csv(OUT.parent / "timeline/people.csv")[["clip", "person", "person_action_label", "pa0", "src"]]
def f1(y, p): tp = ((p == 1) & (y == 1)).sum(); return 2 * tp / max(2 * tp + ((p == 1) & (y == 0)).sum() + ((p == 0) & (y == 1)).sum(), 1)
def scores(tag, d):
    S = []
    for s in range(3):
        run = f"{tag}_s{s}"; hl = np.load(OUT / run / f"human_latents_{d}.npy"); lat = np.load(OUT / run / "latents.npz")
        for h in range(3): lin, _ = A.fit_probe_k(lat["train"], A.Y["person"]["train"], lat["dev"], A.Y["person"]["dev"], h, 2); S.append(A.pred_k(lin, hl)[:, 1])
    return np.mean(S, 0)
w = {d: pd.read_csv(OUT / d / "windows.csv") for d in ("tl_end_dt257", "tl_end_dt500")}
for nm, tag in (("hybrid", "hybrid_release_m"), ("STARS", "stars_release_m")):
    t = {}
    for d in w: x = w[d].copy(); x["s"] = scores(tag, d); t[d] = x.merge(pp, on=["clip", "person"])
    m = t["tl_end_dt257"].merge(t["tl_end_dt500"], on=["clip", "person"], suffixes=("_a", "_b")); y = (m.person_action_label_a == 0).astype(int).values
    th = np.quantile(m.s_a, 1 - y.mean())   # same fraction called avoid as the true rate, per variant (no label tuning beyond the rate)
    tb = np.quantile(m.s_b, 1 - y.mean())
    print(nm, "n", len(m), "avoid", y.sum(), "| AUROC 0.2569 s:", round(A.H.auroc(y, m.s_a.values), 3), " 0.5 s:", round(A.H.auroc(y, m.s_b.values), 3), "| F1 at top-rate cut: 0.2569 s", round(f1(y, (m.s_a >= th).astype(int).values), 3), " 0.5 s", round(f1(y, (m.s_b >= tb).astype(int).values), 3), "| mean score avoid/non: a", round(m.s_a[y == 1].mean(), 3), round(m.s_a[y == 0].mean(), 3), "b", round(m.s_b[y == 1].mean(), 3), round(m.s_b[y == 0].mean(), 3))
