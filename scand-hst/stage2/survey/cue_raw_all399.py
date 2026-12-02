"""Raw cues straight to the classifier (not the 10 derived features): per person, the standardised BlazePose skeleton (99 values) and the head yaw (cos, sin) averaged over the person's observed steps, plus the share of steps where each was observed (103 numbers),
appended to the frozen latents of the 2A hybrid encoders (3 seeds) before the classifier. Person -> robot (AUROC), all 399 survey people, transfer probe (P3) and survey-label CV (P2a); cues real, masked out (zeros, observed share 0) and shuffled across people;
gap-filled and masked trajectories. Usage: CUDA_VISIBLE_DEVICES=<gpu> python stage2/survey/cue_raw_all399.py -> v1_stage2/stage2a/humanlabel/cue_raw_all399.json"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(_SELF.parents[1]))
import all399_eval as E, hum_eval as H
from common import OUT, WS, target_nodes
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
from ours.encoder.data import add_head, add_skeleton, head_input, standardise_skel

store, sp, meta, yp, clips = E.store, E.sp, E.meta, E.yp, E.clips
st2 = add_head(add_skeleton(dict(store)))
def raw_feats(sk, hd):
    ok_s = np.isfinite(sk).all(-1); ok_h = np.isfinite(hd).all(-1)
    ms = np.where(ok_s[..., None], np.nan_to_num(sk), 0).sum(-2) / np.maximum(ok_s.sum(-1), 1)[..., None]; mh = np.where(ok_h[..., None], np.nan_to_num(hd), 0).sum(-2) / np.maximum(ok_h.sum(-1), 1)[..., None]
    return np.concatenate([ms, ok_s.mean(-1)[..., None], mh, ok_h.mean(-1)[..., None]], -1).astype(np.float32)
Rr = raw_feats(st2["skel_x"], st2["head_x"]); RT = {k: target_nodes(store, sp[k])[:2] for k in ("train", "dev")}
Rtr = {k: Rr[RT[k][0], RT[k][1]] for k in RT}; mu, sd = Rtr["train"].mean(0), Rtr["train"].std(0) + 1e-6; Rn = {k: (v - mu) / sd for k, v in Rtr.items()}
D = OUT / "sns_native_all"; cz = np.load(D / "cues.npz")
def survey_raw(mode):
    hh, sk = cz["head"].copy(), cz["skel"].copy(); ee, ss = np.where(np.load(D / "sns_test_v1.npz")["person_valid"]); pm = np.random.default_rng(0).permutation(len(ee))
    if mode == "shuffle": hh[ee, ss], sk[ee, ss] = hh[ee[pm], ss[pm]], sk[ee[pm], ss[pm]]
    if mode == "mask": skx = np.full(sk.shape, np.nan, np.float32); hx = np.full(hh.shape + (2,), np.nan, np.float32)
    else: skx = standardise_skel(sk); hx = head_input(np.nan_to_num(hh), np.isfinite(hh))
    return ((raw_feats(skx, hx)[meta.episode.values, meta.slot.values] - mu) / sd).astype(np.float32)
FS = {m: survey_raw(m) for m in ("real", "mask", "shuffle")}
FAMS = {"filled": "sns_native_all_filled", "masked": "sns_native_all"}
uc = np.unique(clips); rng = np.random.default_rng(0); BIDX = [np.concatenate([np.where(clips == c)[0] for c in rng.choice(uc, len(uc))]) for _ in range(300)]
def run(variant, mode, seeds=(0, 1, 2)):
    out = {"P3": [], "P2a": []}
    for s in seeds:
        tag = f"hybrid_release_m_s{s}"; lat = np.load(OUT / tag / "latents.npz"); hl = np.load(OUT / tag / f"human_latents_{variant}.npy")
        if mode != "none": hl = np.concatenate([hl, FS[mode]], 1)
        xt, xd = (np.concatenate([lat["train"], Rn["train"]], 1), np.concatenate([lat["dev"], Rn["dev"]], 1)) if mode != "none" else (lat["train"], lat["dev"])
        pr = 0
        for h in range(3): lin, _ = E.fit_probe_k(xt, E.Y["person"]["train"], xd, E.Y["person"]["dev"], h, 2); pr = pr + E.pred_k(lin, hl) / 3
        out["P3"].append(pr[:, 1]); out["P2a"].append(E.cv(hl, yp, 2)[:, 1])
    return out
res = {}
for track, variant in FAMS.items():
    R = {m: run(variant, m) for m in ("none", "real", "mask", "shuffle")}; res[track] = {}
    for m, o in R.items():
        res[track][m] = {p: {"per_seed": [float(H.auroc(yp, x)) for x in o[p]], "mean": float(np.mean([H.auroc(yp, x) for x in o[p]])), "ens": float(H.auroc(yp, np.mean(o[p], 0)))} for p in o}
    for ref in ("mask", "shuffle", "none"):
        res[track][f"real_minus_{ref}"] = {}
        for p in ("P3", "P2a"):
            a, b = np.mean(R["real"][p], 0), np.mean(R[ref][p], 0); d = [H.auroc(yp[i], a[i]) - H.auroc(yp[i], b[i]) for i in BIDX]; d = [x for x in d if np.isfinite(x)]
            res[track][f"real_minus_{ref}"][p] = [float(H.auroc(yp, a) - H.auroc(yp, b)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    print(track, {m: {p: round(v[p]["mean"], 3) for p in v} for m, v in res[track].items() if m in R}, flush=True)
    print("   real-mask", res[track]["real_minus_mask"], flush=True)
(OUT / "humanlabel" / "cue_raw_all399.json").write_text(json.dumps(res, indent=1)); print("done")
