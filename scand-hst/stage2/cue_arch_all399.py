"""Visual-cue architectures, person -> robot (avoid vs rest, survey q_person_action), ALL 399 survey people (SNS-native camera trajectories, 2A encoders pretrained on the released trajectories).
A  trajectory only -> latent -> classifier                              (hybrid_release_m)
B  cues + trajectory -> latent (cues are per-step encoder inputs)       (hybrid_release_ms skeleton / _mh head / _msh both)
C  trajectory-only latent, cue FEATURES appended at the classifier      (hybrid_release_m latent + 10 cue features; the cues bypass the latent)
Cue test for B and C: the same model scored with (real) cues, cues MASKED at test time (hidden, as for a person with no cue observed) and cues SHUFFLED across people (another person's cues).
Protocols: P3 (probe on rule-v2 labels of the STARS windows, dev picks the epoch) and P2a (survey labels, 5-fold CV grouped by recording). AUROC, clip bootstrap; paired real-minus-masked and real-minus-shuffled differences.
Embeddings: abl_embed.py with SNS_DIR=sns_native_all (and CUE_MODE=mask|shuffle for B). Usage: CUDA_VISIBLE_DEVICES=0 python stage2/cue_arch_all399.py [seed] [hybrid|stars|starsma] [masked|filled]   (filled: trajectories gap-filled, cues still masked where unobserved)"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import all399_eval as E
from common import OUT, WS, target_nodes
import hum_eval as H

B = WS / "datasets/scand_stars_aligned"; wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


def cue_feats(head, body, hok, bok, pos, rob):
    """10 cue features (same as hum_person_cues.py): mean cos/sin of body and head yaw relative to the walking heading, head-body, head and body relative to the bearing to the robot; 0 where the cue is missing."""
    hd = pos[..., 2]; xy = pos[..., :2]; bearing = np.arctan2((rob[..., :2] - xy)[..., 1], (rob[..., :2] - xy)[..., 0]); F = np.zeros(head.shape[:2] + (10,), np.float32)
    def circ(delta, ok, k):
        n = ok.sum(-1); F[..., k] = np.where(ok, np.cos(delta), 0).sum(-1) / np.maximum(n, 1); F[..., k + 1] = np.where(ok, np.sin(delta), 0).sum(-1) / np.maximum(n, 1)
    circ(wrap(body - hd), bok, 0); circ(wrap(head - hd), hok, 2); circ(wrap(head - body), hok & bok, 4); circ(wrap(head - bearing), hok, 6); circ(wrap(body - bearing), bok, 8); return F


seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0; FAM = sys.argv[2] if len(sys.argv) > 2 else "hybrid"; TRK = sys.argv[3] if len(sys.argv) > 3 else "masked"; DIRN = "sns_native_all" if TRK == "masked" else "sns_native_all_filled";  D = OUT / "sns_native_all"
store, sp, meta, yp, clips = E.store, E.sp, E.meta, E.yp, E.clips
RT = {k: target_nodes(store, sp[k])[:2] for k in ("train", "dev")}
import os   # CUE_REL: released-window cues of the store the encoders were trained on (default the 2A store)
cr = np.load(os.environ.get("CUE_REL", B / "v1_stage2/cues_released.npz")); Fr = cue_feats(cr["head"], cr["body"], cr["head_ok"], cr["body_ok"], store["pos"], store["robot"][:, None])
mu_sd = {}; Ftr = {k: Fr[RT[k][0], RT[k][1]] for k in RT}; mu, sd = Ftr["train"].mean(0), Ftr["train"].std(0) + 1e-6
z = np.load((D if TRK == "masked" else OUT / "sns_native_all_filled") / "sns_test_v1.npz"); cz = np.load(D / "cues.npz"); pos = np.nan_to_num(z["pos"]); rob = z["robot"][:, None]
def survey_feats(mode):
    hh, bb = cz["head"].copy(), cz["body"].copy()
    ee, ss = np.where(z["person_valid"]);
    if mode == "shuffle":
        pm = np.random.default_rng(0).permutation(len(ee)); hh[ee, ss] = cz["head"][ee[pm], ss[pm]]; bb[ee, ss] = cz["body"][ee[pm], ss[pm]]
    hok, bok = np.isfinite(hh), np.isfinite(bb)
    if mode == "mask": hok, bok = hok & False, bok & False
    F = cue_feats(np.nan_to_num(hh), np.nan_to_num(bb), hok, bok, pos, rob)[meta.episode.values, meta.slot.values]; return (F - mu) / sd
Fs = {m: survey_feats(m) for m in ("real", "mask", "shuffle")}
Ftr_n = {k: (v - mu) / sd for k, v in Ftr.items()}


def probe_p3(xt, xd, xh):
    P = 0   # latents are used raw, as in all399_eval.py; the cue features are already standardised with the training mean and std
    for h in range(3): lin, _ = E.fit_probe_k(xt, E.Y["person"]["train"], xd, E.Y["person"]["dev"], h, 2); P = P + E.pred_k(lin, xh) / 3
    return P


def probe_p2a(xh): return E.cv(xh, yp, 2)


def arm(lat_run, human, cues, label):
    """human: file with the human latents; cues: None | 'real' | 'mask' | 'shuffle' (feature version appended at the classifier, trained on real cue features)."""
    lat = np.load(OUT / lat_run / "latents.npz"); hl = np.load(OUT / lat_run / human); xt, xd = lat["train"], lat["dev"]
    if cues: xt, xd, hl = np.concatenate([xt, Ftr_n["train"]], 1), np.concatenate([xd, Ftr_n["dev"]], 1), np.concatenate([hl, Fs[cues]], 1)
    return {"P3": probe_p3(xt, xd, hl), "P2a": probe_p2a(hl)}


def summarize(P):
    return {k: {"AUROC": E.score("person", v)["AUROC"], "ci": E.boot("person", v)} for k, v in P.items()}


def paired(Pa, Pb):
    out = {}
    for k in Pa:
        d = []
        for ix in E.BIDX:
            a, b = H.auroc(yp[ix], Pa[k][ix][:, 1]), H.auroc(yp[ix], Pb[k][ix][:, 1])
            if np.isfinite(a) and np.isfinite(b): d.append(a - b)
        out[k] = {"diff": float(H.auroc(yp, Pa[k][:, 1]) - H.auroc(yp, Pb[k][:, 1])), "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    return out


arms = {}; res = {}
PFX = os.environ.get("RUN_PREFIX", "release")   # RUN_PREFIX=fus: the encoders trained on the fused store (hybrid_fus_m, hybrid_fus_msh, ...)
base = f"{FAM}_{PFX}_m_s{seed}" if FAM != "starsma" else f"stars_release_ma_s{seed}"; HF = f"human_latents_{DIRN}.npy" if FAM == "hybrid" else ("human_latents_sns_native_all.npy" if FAM == "starsma" else "human_latents_sns_native_all_filled.npy")   # starsma: STARS trained with random masking, scored on the masked windows   # STARS cannot mask: filled tracks
arms["A  trajectory only"] = arm(base, HF, None, "A")
for m in ("real", "mask", "shuffle"): arms[f"C  trajectory latent + cue features at the classifier ({m} cues)"] = arm(base, HF, m, "C")
for tag, nm in ((("ms", "skeleton"), ("mh", "head yaw"), ("msh", "skeleton + head yaw"), ("mshc", "skeleton + head yaw + cue target"), ("mshd", "skeleton + head yaw + cue dropout"), ("mshcd", "skeleton + head yaw + cue target + dropout"), ("mcv", "10 derived cue features")) if FAM == "hybrid" else ()):
    run = f"hybrid_{PFX}_{tag}_s{seed}"
    for m, f in (("real", f"human_latents_{DIRN}.npy"), ("mask", f"human_latents_{DIRN}_cuemask.npy"), ("shuffle", f"human_latents_{DIRN}_cueshuffle.npy")):
        if (OUT / run / f).exists() and np.isfinite(np.load(OUT / run / f)).all(): arms[f"B  cues in the encoder: {nm} ({m} cues)"] = arm(run, f, None, "B")   # encoders whose latents are not finite (diverged runs) are skipped
for k, P in arms.items(): res[k] = summarize(P); print(f"{k:78s}", {p: round(v["AUROC"], 3) for p, v in res[k].items()}, flush=True)
pair = {}
for k in list(arms):
    if "(real cues)" in k:
        for m in ("mask", "shuffle"):
            o = k.replace("(real cues)", f"({m} cues)")
            if o in arms: pair[f"{k.split('(')[0].strip()} real - {m}"] = paired(arms[k], arms[o])
for k, v in pair.items(): print(f"{k:70s}", {p: (round(x["diff"], 3), [round(c, 3) for c in x["ci"]]) for p, x in v.items()})
(OUT / "humanlabel" / ((f"cue_arch_all399_s{seed}.json" if TRK == "masked" else f"cue_arch_all399_filled_s{seed}.json") if FAM == "hybrid" else f"cue_arch_all399_{FAM}_s{seed}.json")).write_text(json.dumps({"arms": res, "paired": pair, "n": int(len(yp)), "avoid": int(yp.sum()), "seed": seed}, indent=1))
