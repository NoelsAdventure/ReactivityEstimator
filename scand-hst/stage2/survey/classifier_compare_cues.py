"""[WITH VISUAL CUES AT THE CLASSIFIER] Same as classifier_compare_survey.py but the 10 cue features of cue_arch_all399.py (HMR2 body / head yaw relative to walking heading and to the bearing to the robot; 0 where unobserved, standardised with the train mean/std) are appended to every encoder latent, for the fit (train nodes, released-window cues), the dev nodes and the 399 survey people (real cues).
One table: STARS / hybrid / MT, both directions, on (a) heuristic validation (STARS dev nodes, heuristic labels) and (b) Survey 399 (SNS human labels).
ONE protocol for all: standardised logistic regression (C=0.3, no class weights) fit on the STARS TRAIN nodes only (5-class robot-person STARS labels; binary person-robot rule-v2 avoid), frozen encoders (seed 0).
(a) scored on the STARS dev nodes. (b) the same fitted probes applied to the 399 SNS people (filled windows; STARS/hybrid human latents from abl_embed; MT latents built from the same survey windows, last 2 s, 5 fps, neighbours = other people of the clip within 10 m, no pose, no robot).
robot-person = 5-class argmax, macro-F1 over avoid/follow/not consider (+ per class). person-robot = F1 of avoid at 0.5, at a threshold tuned on the TRAIN nodes only (out-of-fold, recording-grouped), and for the survey also at a threshold tuned on survey labels leave-recording-out (the p2r_improve.json convention). AUROC for reference. CIs: bootstrap over recordings (dev) / clips (survey).
Usage: CUDA_VISIBLE_DEVICES=3 SNS_DIR=sns_native_all_filled PYTHONPATH=src:stage2 python stage2/classifier_compare_survey.py (venv scand-hst). Output reports/classifier_compare_cues.{md,json}"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import os, sys, json, warnings
from pathlib import Path
os.environ.setdefault("SNS_DIR", "sns_native_all_filled"); warnings.filterwarnings("ignore")
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(_SELF.parents[1]))
from common import OUT, WS, load_store, split_indices, target_nodes
import all399_eval as A
from scand_hst.mt.build_windows import N_NB, NB_RADIUS, OBS_F
from scand_hst.mt.build_windows_vit import UID
from scand_hst.mt.finetune import CKPT_ROOT, make_model
from scand_hst.mt.latent_ft import run_traj_only
GRID = np.arange(OBS_F) * 0.2; REP = _SELF.parents[2] / "reports"
st = load_store(); sp = split_indices(st); er = []; ntr = 0
for k in ("train", "dev"):
    r, p, _ = target_nodes(st, sp[k]); er += list(r)
    if k == "train": ntr = len(r)
er = np.array(er); rec = st["recording"][er]; n = len(er); tr, dv = np.arange(ntr), np.arange(ntr, n)
yr = np.concatenate([A.Y["robot"]["train"], A.Y["robot"]["dev"]]).astype(int); ya = (np.concatenate([A.Y["person"]["train"], A.Y["person"]["dev"]]) == 1).astype(int)
# ---- MT latents for the survey people
z = np.load(OUT / "sns_native_all_filled" / "sns_test_v1.npz"); me, ms = A.meta.episode.values, A.meta.slot.values; m_ = len(me)
tgt = np.full((m_, 30, 2), np.nan, np.float32); nb = np.full((m_, N_NB, OBS_F, 2), np.nan, np.float32); kk = np.zeros(m_, int)
for i, (e, s) in enumerate(zip(me, ms)):
    t = z["t_s"][e]; tg = t[-1] - GRID[-1] + GRID; v = z["pos_valid"][e]; xy = z["pos"][e, :, :, :2]
    f = lambda q: np.stack([np.interp(tg, t[v[q]], xy[q, v[q], c]) for c in range(2)], 1).astype(np.float32)
    tgt[i, :OBS_F] = f(s); cand = []
    for q in np.where(z["person_valid"][e])[0]:
        if q == s or v[q].sum() < 5: continue
        g = f(q); d = float(np.linalg.norm(g[-1] - tgt[i, OBS_F - 1]))
        if d <= NB_RADIUS: cand.append((d, g))
    cand.sort(key=lambda x: x[0])
    for j, (_, g) in enumerate(cand[:N_NB]): nb[i, j] = g
    kk[i] = min(len(cand), N_NB)
d = dict(target=tgt, nb_obs=nb, k=kk, pose_t=np.full((m_, OBS_F, len(UID), 3), np.nan, np.float32), pose_nb=np.full((m_, N_NB, OBS_F, len(UID), 3), np.nan, np.float32))
mt = make_model("traj_only", "cuda:0"); mt.load_state_dict(torch.load(CKPT_ROOT / "traj_only_s0" / "best.pt", map_location="cpu", weights_only=False)["model"]); mt.eval()
mt_sv = run_traj_only(mt, d); print("survey MT latents", mt_sv.shape, "neighbour counts", np.bincount(kk, minlength=6), "norm median", np.median(np.linalg.norm(mt_sv, axis=1)).round(2), flush=True)
LAT = {nm: np.vstack([np.load(OUT / r / "latents.npz")[s] for s in ("train", "dev")]) for nm, r in (("STARS", "stars_release_m_s0"), ("Hybrid", "hybrid_release_m_s0"))}; LAT["MT"] = np.load(OUT / "mt_full_traj_latents.npy")
SV = {nm: np.load(OUT / r / "human_latents_sns_native_all_filled.npy")[A.KEEP] for nm, r in (("STARS", "stars_release_m_s0"), ("Hybrid", "hybrid_release_m_s0"))}; SV["MT"] = mt_sv

# ---- 10 cue features (cue_arch_all399.py recipe)
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
def cue_feats(head, body, hok, bok, pos, rob):
    hd = pos[..., 2]; xy = pos[..., :2]; bearing = np.arctan2((rob[..., :2] - xy)[..., 1], (rob[..., :2] - xy)[..., 0]); F = np.zeros(head.shape[:2] + (10,), np.float32)
    def circ(delta, ok, k):
        nn = ok.sum(-1); F[..., k] = np.where(ok, np.cos(delta), 0).sum(-1) / np.maximum(nn, 1); F[..., k + 1] = np.where(ok, np.sin(delta), 0).sum(-1) / np.maximum(nn, 1)
    circ(wrap(body - hd), bok, 0); circ(wrap(head - hd), hok, 2); circ(wrap(head - body), hok & bok, 4); circ(wrap(head - bearing), hok, 6); circ(wrap(body - bearing), bok, 8); return F
cr = np.load(WS / "datasets/scand_stars_aligned/v1_stage2/cues_released.npz"); Fr = cue_feats(cr["head"], cr["body"], cr["head_ok"], cr["body_ok"], st["pos"], st["robot"][:, None])
Fall = np.vstack([Fr[target_nodes(st, sp[k])[0], target_nodes(st, sp[k])[1]] for k in ("train", "dev")]); mu, sd = Fall[:ntr].mean(0), Fall[:ntr].std(0) + 1e-6; Fall = (Fall - mu) / sd
cz = np.load(OUT / "sns_native_all" / "cues.npz"); hh, bb = cz["head"], cz["body"]; hok, bok = np.isfinite(hh), np.isfinite(bb)
Fs_all = cue_feats(np.nan_to_num(hh), np.nan_to_num(bb), hok, bok, np.nan_to_num(z["pos"]), z["robot"][:, None]); Fs = (Fs_all[me, ms] - mu) / sd
print("cue coverage: train/dev nodes with any head cue", round(float((np.abs(Fall[:, 2:4]).sum(1) > 0).mean()), 3), "| survey", round(float((np.abs(Fs[:, 2:4] * sd[2:4] + mu[2:4]).sum(1) > 1e-6).mean()), 3), flush=True)
for nm in LAT: LAT[nm] = np.hstack([LAT[nm], Fall]); SV[nm] = np.hstack([SV[nm], Fs])
yr_s, yp_s = np.asarray(A.yr).astype(int), np.asarray(A.yp).astype(int); clips = np.asarray(A.clips); rec_s = A.meta.recording.values
mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.3))
def f1b(y, p): tp = ((p == 1) & (y == 1)).sum(); return 2 * tp / max(2 * tp + ((p == 1) & (y == 0)).sum() + ((p == 0) & (y == 1)).sum(), 1)
def best_thr(s, y): c = np.unique(np.quantile(s, np.linspace(0.3, 0.995, 120))); return max(c, key=lambda t: f1b(y, (s >= t).astype(int)))
def tune_train(x, y, g):
    o = np.zeros(len(y))
    for a, b in GroupKFold(5).split(x, y, g): o[b] = mk().fit(x[a], y[a]).predict_proba(x[b])[:, 1]
    return best_thr(o, y)
def survey_cv_pred(s, y, g):   # leave-recording-out threshold tuned on survey labels (p2r_improve convention), pooled
    p = np.zeros(len(y), int)
    for a, b in GroupKFold(5).split(s, y, g): p[b] = (s[b] >= best_thr(s[a], y[a])).astype(int)
    return p
NAMES = ["r2p macro-F1", "F1 avoid", "F1 follow", "F1 not consider", "p2r F1 avoid @0.5", "p2r F1 avoid @train-tuned", "p2r F1 avoid @survey-tuned", "p2r AUROC"]
def boot(fn, groups, B=300):
    base = fn(np.arange(len(groups))); ug = np.unique(groups); gi = [np.where(groups == u)[0] for u in ug]; rng = np.random.default_rng(0)
    Bs = np.array([fn(np.concatenate([gi[i] for i in rng.integers(0, len(ug), len(ug))])) for _ in range(B)]); return np.array(base), np.nanpercentile(Bs, [2.5, 97.5], axis=0)
res = {}
for nm in ("STARS", "Hybrid", "MT"):
    x, xs = LAT[nm], SV[nm]; m5 = mk().fit(x[tr], yr[tr]); ma = mk().fit(x[tr], ya[tr]); t = tune_train(x[tr], ya[tr], rec[tr])
    # (a) heuristic validation = dev nodes
    pr, pa = m5.predict(x[dv]), ma.predict_proba(x[dv])[:, 1]; y5, yb = yr[dv], ya[dv]
    def fa(i): f = f1_score(y5[i], pr[i], labels=[0, 1, 4], average=None, zero_division=0); return [f.mean(), *f, f1b(yb[i], (pa[i] >= .5).astype(int)), f1b(yb[i], (pa[i] >= t).astype(int)), np.nan, roc_auc_score(yb[i], pa[i])]
    res[(nm, "val")] = (*boot(fa, rec[dv]), t)
    # (b) Survey 399: same probes
    prs, pas = m5.predict(xs), ma.predict_proba(xs)[:, 1]; pcv = survey_cv_pred(pas, yp_s, rec_s)
    def fs(i): f = f1_score(yr_s[i], prs[i], labels=[0, 1, 4], average=None, zero_division=0); return [f.mean(), *f, f1b(yp_s[i], (pas[i] >= .5).astype(int)), f1b(yp_s[i], (pas[i] >= t).astype(int)), f1b(yp_s[i], pcv[i]), roc_auc_score(yp_s[i], pas[i])]
    res[(nm, "survey")] = (*boot(fs, clips), t); print(nm, "val", np.round(res[(nm, "val")][0], 3), "survey", np.round(res[(nm, "survey")][0], 3), "train-tuned thr", round(t, 3), flush=True)
L = []
for k, ttl in (("val", "Heuristic validation (STARS dev nodes, 2,011 people, heuristic labels)"), ("survey", "Survey 399 (SNS human labels)")):
    L += [f"**{ttl}**", "", "| encoder | " + " | ".join(NAMES) + " |", "|---|" + "---|" * len(NAMES)]
    for nm in ("STARS", "Hybrid", "MT"):
        b, ci, _ = res[(nm, k)]; L.append(f"| {nm} | " + " | ".join("n/a" if np.isnan(b[i]) else f"{b[i]:.2f} [{ci[0, i]:.2f}, {ci[1, i]:.2f}]" for i in range(len(NAMES))) + " |")
    L.append("")
open(REP / "classifier_compare_cues.md", "w").write("\n".join(L)); json.dump({f"{a}|{b}": {"metrics": dict(zip(NAMES, [None if np.isnan(v) else float(v) for v in r[0]])), "ci": [[None if np.isnan(v) else float(v) for v in row] for row in r[1]], "train_tuned_threshold": float(r[2])} for (a, b), r in res.items()}, open(REP / "classifier_compare_cues.json", "w"), indent=1)
print("\n".join(L)); print("survey avoid", int(yp_s.sum()), "of", len(yp_s), "| r2p human class counts", np.bincount(yr_s, minlength=5))
