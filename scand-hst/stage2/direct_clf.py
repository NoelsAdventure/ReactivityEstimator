"""No-latent supervised model: the HST trajectory encoder (attention over the person's steps, with the robot-context block) pooled over steps and fed straight to a classifier, trained end to end on labels.
There is no VAE, no latent bottleneck (the mu / log-variance layers are not used), no decoder, no KL term and no reconstruction loss.
Cue variants (--cues): none | attn (skeleton + head yaw as per-step inputs INTO the attention) | clf (the 10 cue features concatenated at the classifier) | both.
Initialisation (--init): scratch (random weights) | pretrained (encoder weights of the label-free hybrid: hybrid_release_m for none/clf, hybrid_release_msh for attn/both; the VAE-only layers are ignored).
Labels: direction person = rule-v2 avoid labels on the STARS windows (binary), direction robot = released STARS labels (5-class). Training windows: the 2A (released) train split, early stopping on its dev split. The survey people are never used for training.
Test: all 399 survey people, scored with the cues real, masked out (hidden) and shuffled across people, on gap-filled and on masked trajectories; AUROC (person) or F1_3 (robot). Predictions are saved for paired tests.
Usage: source stage2/env.sh; CUDA_VISIBLE_DEVICES=0 python stage2/direct_clf.py --seed 0 --cues attn --init scratch --direction person"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, tensorflow as tf
sys.path.insert(0, str(Path(__file__).parent))
from common import OUT, WS, load_store, metrics, split_indices, target_nodes
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
from ours.encoder.data import add_cuevec, add_head, add_skeleton, cuevec_array, head_input, make_batch, scale, standardise_skel
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
from ours.encoder.model import HybridVAE
from p2r_data import rule_v2
from hum_eval import auroc
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--cues", default="none", choices=["none", "attn", "clf", "both", "raw", "attn10", "both10"]); ap.add_argument("--init", default="scratch", choices=["scratch", "pretrained"])
ap.add_argument("--direction", default="person", choices=["person", "robot"]); ap.add_argument("--epochs", type=int, default=0); ap.add_argument("--tag", default="direct")
a = ap.parse_args(); K = 5 if a.direction == "robot" else 2; attn = a.cues in ("attn", "both"); cv = a.cues in ("attn10", "both10"); raw = a.cues == "raw"; clf = a.cues in ("clf", "both", "both10", "raw"); FDIM = 103 if raw else 10   # attn: skeleton + head yaw into the attention; cv: the 10 derived features into the attention; clf: 10 features at the classifier; raw: 103 raw summary numbers at the classifier
EP, PAT = (a.epochs or (60 if a.init == "scratch" else 30)), (8 if a.init == "scratch" else 5); LR_ENC, LR_HEAD = (4.37e-4, 1e-3) if a.init == "scratch" else (1e-4, 1e-2)
tf.random.set_seed(a.seed); rng = np.random.default_rng(a.seed); wrap = lambda x: (x + np.pi) % (2 * np.pi) - np.pi
for g in tf.config.list_physical_devices("GPU"): tf.config.experimental.set_memory_growth(g, True)
B = WS / "datasets/scand_stars_aligned"; store = load_store(); sp = split_indices(store); s = scale()
if attn or raw: store = add_head(add_skeleton(store))
if cv: store = add_cuevec(store)
store["target"] = (store["label"].astype(np.int64) if a.direction == "robot" else (rule_v2(store["robot"][:, None, :10, :2], store["pos"][:, :, :10, :2]) & store["person_valid"]).astype(np.int64))


def cue_feats(head, body, hok, bok, pos, rob):
    """10 cue features: mean cos/sin of body and head yaw relative to the walking heading, head-body, head and body relative to the bearing to the robot (0 where the cue is missing)."""
    hd = pos[..., 2]; xy = pos[..., :2]; bearing = np.arctan2((rob[..., :2] - xy)[..., 1], (rob[..., :2] - xy)[..., 0]); F = np.zeros(head.shape[:2] + (10,), np.float32)
    def circ(delta, ok, k):
        n = ok.sum(-1); F[..., k] = np.where(ok, np.cos(delta), 0).sum(-1) / np.maximum(n, 1); F[..., k + 1] = np.where(ok, np.sin(delta), 0).sum(-1) / np.maximum(n, 1)
    circ(wrap(body - hd), bok, 0); circ(wrap(head - hd), hok, 2); circ(wrap(head - body), hok & bok, 4); circ(wrap(head - bearing), hok, 6); circ(wrap(body - bearing), bok, 8); return F


cr = np.load(B / "v1_stage2/cues_released.npz"); Fr = cue_feats(cr["head"], cr["body"], cr["head_ok"], cr["body_ok"], store["pos"], store["robot"][:, None])
r_, p_, _ = target_nodes(store, sp["train"]); mu, sd = Fr[r_, p_].mean(0), Fr[r_, p_].std(0) + 1e-6; Fn = ((Fr - mu) / sd).astype(np.float32)   # training-window cue features, standardised with the training mean and std

if raw:
    def raw_feats(sk, hd):
        ok_s = np.isfinite(sk).all(-1); ok_h = np.isfinite(hd).all(-1)
        ms = np.where(ok_s[..., None], np.nan_to_num(sk), 0).sum(-2) / np.maximum(ok_s.sum(-1), 1)[..., None]; mh = np.where(ok_h[..., None], np.nan_to_num(hd), 0).sum(-2) / np.maximum(ok_h.sum(-1), 1)[..., None]
        return np.concatenate([ms, ok_s.mean(-1)[..., None], mh, ok_h.mean(-1)[..., None]], -1).astype(np.float32)
    Rr = raw_feats(store["skel_x"], store["head_x"]); mu_r, sd_r = Rr[r_, p_].mean(0), Rr[r_, p_].std(0) + 1e-6; Fn = ((Rr - mu_r) / sd_r).astype(np.float32); store.pop("skel_x"); store.pop("head_x")   # the raw cues reach the classifier only, never the encoder
model = HybridVAE(skeleton=attn, head=attn, cuevec=cv); head = tf.keras.layers.Dense(K)
tb = lambda st, idx: {k: tf.constant(v) for k, v in make_batch(st, idx, s).items()}


def pooled(b, training):
    """HST human backbone + robot context, masked mean over each person's observed steps, concatenated with the pooled robot tokens: [B, A, 256]. No mu / logvar layers."""
    h, _ = model.human({k: b[k] for k in ("agents/position", "agents/orientation", "time_s", "agents/keypoints", "agents/gaze", "agents/cuevec") if k in b}, training=training)
    tok = model.robot({"agents/position": b["robot/position"], "agents/orientation": b["robot/orientation"], "time_s": b["robot/time_s"]}, training=training)
    if model.ctx is not None: h = model.ctx(h, tok, b["robot_valid"], training=training)
    hv = tf.cast(b["step_valid"] & b["person_valid"][..., None], h.dtype); pl = tf.reduce_sum(h * hv[..., None], 2) / tf.maximum(tf.reduce_sum(hv, 2)[..., None], 1.0)
    rv = tf.cast(b["robot_valid"], tok.dtype); rp = tf.reduce_sum(tok * rv[..., None], 1) / tf.maximum(tf.reduce_sum(rv, 1)[:, None], 1.0)
    return tf.concat([tf.tile(rp[:, None, :], [1, tf.shape(pl)[1], 1]), pl], -1)


def logits(b, fb, training):
    f = pooled(b, training)
    if clf: f = tf.concat([f, fb], -1)
    return head(f)


fb_of = lambda F, idx, A: tf.constant(F[np.asarray(idx)][:, :A]) if clf else tf.zeros([len(idx), A, 0])
b0 = tb(store, sp["train"][:2]); head(tf.zeros([1, 256 + (FDIM if clf else 0)])); model(b0, training=False)
if a.init == "pretrained":
    src = f"hybrid_release_{'msh' if attn else ('mcv' if cv else 'm')}_s{a.seed}"; model.load_weights(str(OUT / src / "best.weights.h5")); print("loaded", src, flush=True)
o_enc = tf.keras.optimizers.AdamW(learning_rate=LR_ENC, weight_decay=1e-4); o_head = tf.keras.optimizers.Adam(learning_rate=LR_HEAD)


@tf.function
def step(b, fb, y, m):
    with tf.GradientTape() as t:
        lg = logits(b, fb, True); ce = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=tf.where(m, y, 0), logits=lg); loss = tf.reduce_sum(ce * tf.cast(m, tf.float32)) / tf.maximum(tf.reduce_sum(tf.cast(m, tf.float32)), 1.0)
    tv = [v for v in model.trainable_variables]; hv_ = head.trainable_variables; g = t.gradient(loss, tv + hv_)
    pairs = [(x, v) for x, v in zip(g[:len(tv)], tv) if x is not None]; g2 = [x for x, _ in pairs]; g2, _ = tf.clip_by_global_norm(g2, 1.0)
    o_enc.apply_gradients(zip(g2, [v for _, v in pairs])); o_head.apply_gradients(zip(g[len(tv):], hv_)); return loss


def predict(st, idx, F=None, bs=64):
    P = []
    for k in range(0, len(idx), bs):
        sub = idx[k:k + bs]; b = tb(st, sub); A = b["agents/position"].shape[1]; p = tf.nn.softmax(logits(b, fb_of(F, sub, A), False)).numpy(); P.append(p[st["person_valid"][sub][:, :A]])
    return np.concatenate(P)


def labels_of(st, idx): return np.concatenate([st["target"][i][st["person_valid"][i]] for i in idx])


def dev_metric(y, p):
    pr = p.argmax(1)
    return metrics(y, pr)["macro_F1_3"] if K == 5 else float(np.mean([(pr[y == c] == c).mean() for c in (0, 1) if (y == c).any()]))


run = OUT / f"{a.tag}_{a.cues}_{a.init}_{a.direction}_s{a.seed}"; run.mkdir(parents=True, exist_ok=True)
best, bad, best_w, log, t0 = -1, 0, None, [], time.time(); yd = labels_of(store, sp["dev"])
for ep in range(1, EP + 1):
    perm = rng.permutation(sp["train"]); tr = 0
    for k in range(0, len(perm), 32):
        sub = perm[k:k + 32]; b = tb(store, sub); A = b["agents/position"].shape[1]; y = tf.constant(store["target"][sub][:, :A].astype(np.int32)); m = tf.constant(store["person_valid"][sub][:, :A])
        tr += float(step(b, fb_of(Fn, sub, A), y, m)) * len(sub)
    dv = dev_metric(yd, predict(store, sp["dev"], Fn)); log.append({"epoch": ep, "train_loss": tr / len(perm), "dev": dv})
    print(f"ep {ep:3d} train {tr / len(perm):.4f} dev {dv:.4f} {time.time() - t0:.0f}s", flush=True)
    if dv > best + 1e-4: best, bad, best_w = dv, 0, ([v.numpy() for v in model.variables], [v.numpy() for v in head.variables])
    else:
        bad += 1
        if bad >= PAT: break
for v, w in zip(model.variables, best_w[0]): v.assign(w)
for v, w in zip(head.variables, best_w[1]): v.assign(w)

# ---- survey test, all 399 people: cues real / masked / shuffled, gap-filled and masked trajectories
D = OUT / "sns_native_all"; meta = pd.read_csv(D / "people.csv"); cz = np.load(D / "cues.npz"); yr = meta.label.values; yp = (meta.person_action_label.values == 0).astype(int); ytest = yr if a.direction == "robot" else yp
res = {}; probs = {}
for track, d in (("filled", "sns_native_all_filled"), ("masked", "sns_native_all")):
    z = np.load(OUT / d / "sns_test_v1.npz"); st = {k: z[k] for k in z.files}; E = len(st["robot"]); idx = np.arange(E); res[track] = {}
    ee, ss = np.where(st["person_valid"]); pm = np.random.default_rng(0).permutation(len(ee))
    for mode in (("real", "mask", "shuffle") if a.cues != "none" else ("real",)):
        hh, bb, sk = cz["head"].copy(), cz["body"].copy(), cz["skel"].copy()
        if mode == "shuffle": hh[ee, ss], bb[ee, ss], sk[ee, ss] = hh[ee[pm], ss[pm]], bb[ee[pm], ss[pm]], sk[ee[pm], ss[pm]]
        if mode == "mask": hok = np.zeros(hh.shape, bool); bok = hok.copy(); skx = np.full(sk.shape, np.nan, np.float32)
        else: hok, bok, skx = np.isfinite(hh), np.isfinite(bb), standardise_skel(sk)
        if attn: st["skel_x"] = skx; st["head_x"] = head_input(np.nan_to_num(hh), hok)
        F10 = cue_feats(np.nan_to_num(hh), np.nan_to_num(bb), hok, bok, np.nan_to_num(st["pos"]), st["robot"][:, None])
        if cv: st["cue_vec"] = cuevec_array(F10, mu, sd, hok.any(-1) | bok.any(-1))
        if raw: Fs = ((raw_feats(skx, head_input(np.nan_to_num(hh), hok)) - mu_r) / sd_r).astype(np.float32)
        else: Fs = ((F10 - mu) / sd).astype(np.float32) if clf else None
        P = predict(st, idx, Fs); probs[f"{track}_{mode}"] = P
        res[track][mode] = ({"AUROC": float(auroc(yp, P[:, 1]))} if a.direction == "person" else {"F1_3": float(metrics(yr, P.argmax(1))["macro_F1_3"])})
        print(track, mode, res[track][mode], flush=True)
np.savez_compressed(run / "survey_probs.npz", **probs)
(run / "run.json").write_text(json.dumps({"run_id": run.name, "seed": a.seed, "cues": a.cues, "init": a.init, "direction": a.direction, "epochs_run": ep, "best_dev": best, "survey": res, "log": log}, indent=1)); print("done")
