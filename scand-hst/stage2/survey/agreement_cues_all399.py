"""Annotator-agreement subsets (top vote share at least 0 / 50 / 60 / 70 / 80%) for the models WITH visual cues at the classifier (real cues): the 10 cue features appended to the frozen latents, as in cue_arch_all399.py.
Families: hybrid and STARS on gap-filled tracks, hybrid and the masked-trained STARS on masked tracks; 3 encoder seeds each, ensembles of the 3; transfer probe (P3) and survey-label CV (P2a). AUROC with clip bootstrap.
Usage: CUDA_VISIBLE_DEVICES=<gpu> python stage2/survey/agreement_cues_all399.py -> v1_stage2/stage2a/humanlabel/agreement_cues.json"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(_SELF.parents[1]))
import all399_eval as E, hum_eval as H
from common import OUT, WS, target_nodes

B = WS / "datasets/scand_stars_aligned"; D = OUT / "sns_native_all"; wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
store, sp, meta, yp, clips = E.store, E.sp, E.meta, E.yp, E.clips
def cue_feats(head, body, hok, bok, pos, rob):
    hd = pos[..., 2]; xy = pos[..., :2]; bearing = np.arctan2((rob[..., :2] - xy)[..., 1], (rob[..., :2] - xy)[..., 0]); F = np.zeros(head.shape[:2] + (10,), np.float32)
    def circ(delta, ok, k):
        n = ok.sum(-1); F[..., k] = np.where(ok, np.cos(delta), 0).sum(-1) / np.maximum(n, 1); F[..., k + 1] = np.where(ok, np.sin(delta), 0).sum(-1) / np.maximum(n, 1)
    circ(wrap(body - hd), bok, 0); circ(wrap(head - hd), hok, 2); circ(wrap(head - body), hok & bok, 4); circ(wrap(head - bearing), hok, 6); circ(wrap(body - bearing), bok, 8); return F
RT = {k: target_nodes(store, sp[k])[:2] for k in ("train", "dev")}
cr = np.load(B / "v1_stage2/cues_released.npz"); Fr = cue_feats(cr["head"], cr["body"], cr["head_ok"], cr["body_ok"], store["pos"], store["robot"][:, None])
Ftr = {k: Fr[RT[k][0], RT[k][1]] for k in RT}; mu, sd = Ftr["train"].mean(0), Ftr["train"].std(0) + 1e-6; Ftr_n = {k: (v - mu) / sd for k, v in Ftr.items()}
cz = np.load(D / "cues.npz")
def survey_feats(track):
    z = np.load(D / ("sns_test_v1.npz" if track == "masked" else "sns_test_filled.npz")); pos = np.nan_to_num(z["pos"]); rob = z["robot"][:, None]
    hh, bb = cz["head"], cz["body"]; F = cue_feats(np.nan_to_num(hh), np.nan_to_num(bb), np.isfinite(hh), np.isfinite(bb), pos, rob)[meta.episode.values, meta.slot.values]; return (F - mu) / sd
FS = {"masked": survey_feats("masked"), "filled": survey_feats("filled")}
FAMS = {"hybrid + cues, filled": ("hybrid_release_m", "sns_native_all_filled", "filled"), "STARS + cues, filled": ("stars_release_m", "sns_native_all_filled", "filled"),
        "hybrid + cues, masked": ("hybrid_release_m", "sns_native_all", "masked"), "STARS + cues, masked": ("stars_release_ma", "sns_native_all", "masked")}
PA = meta[[f"pa{i}" for i in range(5)]].values; top = PA.max(1); THR = [0.0, 0.5, 0.6, 0.7, 0.8]
P = {}
for fam, (tag, variant, track) in FAMS.items():
    for prot in ("P3", "P2a"):
        ens = 0
        for s in (0, 1, 2):
            lat = np.load(OUT / f"{tag}_s{s}" / "latents.npz"); hl = np.concatenate([np.load(OUT / f"{tag}_s{s}" / f"human_latents_{variant}.npy"), FS[track]], 1)
            if prot == "P3":
                pr = 0
                for h in range(3): lin, _ = E.fit_probe_k(np.concatenate([lat["train"], Ftr_n["train"]], 1), E.Y["person"]["train"], np.concatenate([lat["dev"], Ftr_n["dev"]], 1), E.Y["person"]["dev"], h, 2); pr = pr + E.pred_k(lin, hl) / 3
            else: pr = E.cv(hl, yp, 2)
            ens = ens + pr / 3
        P[(fam, prot)] = ens[:, 1]
    print("done", fam, flush=True)
uc = np.unique(clips); rng = np.random.default_rng(0); BIDX = [np.concatenate([np.where(clips == c)[0] for c in rng.choice(uc, len(uc))]) for _ in range(300)]
out = {"thresholds": {}}
for thr in THR:
    keep = top >= thr; ks = np.where(keep)[0]; kk = np.zeros(len(yp), bool); kk[ks] = True; row = {"people": int(keep.sum()), "avoid": int(yp[keep].sum()), "models": {}}
    for (fam, prot), sc in P.items():
        d = []
        for ix in BIDX:
            ix = ix[kk[ix]]
            if len(np.unique(yp[ix])) == 2: d.append(H.auroc(yp[ix], sc[ix]))
        row["models"][f"{fam} | {prot}"] = {"AUROC": float(H.auroc(yp[ks], sc[ks])), "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    out["thresholds"][str(thr)] = row; print(f"threshold {thr:.1f}: keep {row['people']} (avoid {row['avoid']})", {k: round(v["AUROC"], 3) for k, v in row["models"].items() if k.endswith("P3")}, flush=True)
(OUT / "humanlabel" / "agreement_cues.json").write_text(json.dumps(out, indent=1)); print("done")
