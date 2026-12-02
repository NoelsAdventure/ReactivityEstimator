"""Arm B2 (hybrid): end-to-end fine-tuning of a pretrained hybrid encoder with the label loss. Dense(K) head on [muRobot | muHuman] posterior means, cross-entropy on the TRAINING labels only (STARS labels for
direction robot, rule-v2 labels for direction person), encoder lr 1e-4 (AdamW wd 1e-4), head lr 1e-2, batch 32, up to 30 epochs, early stopping on dev macro-F1_3 (robot) or balanced accuracy (person), patience 5, no
reconstruction term. Human labels are never used. Inputs follow the pretrained model: --skeleton adds BlazePose keypoints, --head adds the head yaw ([cos, sin], window frame) as per-step HST inputs.
Usage: source stage2/env.sh; S2_STORE=.. S2_OUT=.. CUDA_VISIBLE_DEVICES=1 python stage2/abl_finetune_hybrid.py --seed 0 [--from hybrid_lidar_m] [--skeleton] [--head] [--direction robot|person] [--out-tag hybrid_lidar_ft] [--extra sns_lidar_gap]"""
import argparse, json, time
import numpy as np, pandas as pd, tensorflow as tf
from common import OUT, load_store, metrics, split_indices
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
from ours.encoder.data import add_head, add_skeleton, head_input, make_batch, scale, standardise_skel
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
from ours.encoder.model import HybridVAE
from hum_eval import auroc

ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--from", dest="src", default="hybrid_lidar_m"); ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--patience", type=int, default=5)
ap.add_argument("--extra", default=""); ap.add_argument("--skeleton", action="store_true"); ap.add_argument("--head", action="store_true"); ap.add_argument("--direction", default="robot", choices=["robot", "person"]); ap.add_argument("--out-tag", default="hybrid_lidar_ft"); a = ap.parse_args()
tf.random.set_seed(a.seed); rng = np.random.default_rng(a.seed); K = 5 if a.direction == "robot" else 2
for g in tf.config.list_physical_devices("GPU"): tf.config.experimental.set_memory_growth(g, True)
store = load_store(); sp = split_indices(store); s = scale()
if a.skeleton: store = add_skeleton(store)
if a.head: store = add_head(store)
if a.direction == "person": store["label"] = np.load(OUT.parent / "rule_v2.npy").astype(np.int64)  # rule-v2 avoid labels on the lidar windows
model = HybridVAE(skeleton=a.skeleton, head=a.head); head = tf.keras.layers.Dense(K)
tb = lambda st, idx: {k: tf.constant(v) for k, v in make_batch(st, idx, s).items()}
model(tb(store, sp["train"][:2]), training=False); model.load_weights(str(OUT / f"{a.src}_s{a.seed}" / "best.weights.h5")); head(tf.zeros([1, 256]))
o_enc = tf.keras.optimizers.AdamW(learning_rate=1e-4, weight_decay=1e-4); o_head = tf.keras.optimizers.Adam(learning_rate=1e-2)


def human_store(d):
    z = np.load(OUT / d / "sns_test_v1.npz"); st = {k: z[k] for k in z.files}
    if a.skeleton and d == "sns_lidar": st["skel_x"] = standardise_skel(np.load(OUT / d / "skel_windows.npz")["skel"])
    if a.head:
        from cue_windows import human_head_body
        hh, _ = human_head_body(OUT / d); st["head_x"] = head_input(np.nan_to_num(hh), np.isfinite(hh))
    meta = pd.read_csv(OUT / d / "people_robot.csv"); return st, meta, (meta["label"].values if a.direction == "robot" else (pd.read_csv(OUT / d / "people.csv")["label"].values == 0).astype(int))


hstore, meta, yh = human_store("sns_lidar")
if a.skeleton and a.extra: raise SystemExit("--extra with --skeleton needs skeleton windows for that set (not built)")


def feats(b, training):
    mu, _, nv = model.encode(b, training); A = mu.shape[1] - 1
    return tf.concat([tf.tile(mu[:, :1], [1, A, 1]), mu[:, 1:]], -1)


def lab(st, idx, A): return tf.constant(st["label"][np.asarray(idx)][:, :A].astype(np.int32)), tf.constant(st["person_valid"][np.asarray(idx)][:, :A])


@tf.function
def step(b, y, m):
    with tf.GradientTape() as t:
        lg = head(feats(b, True)); ce = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=tf.where(m, y, 0), logits=lg); loss = tf.reduce_sum(ce * tf.cast(m, tf.float32)) / tf.maximum(tf.reduce_sum(tf.cast(m, tf.float32)), 1.0)
    tv = model.trainable_variables; g = t.gradient(loss, tv + head.trainable_variables); g, _ = tf.clip_by_global_norm(g, 1.0)
    o_enc.apply_gradients(zip(g[:len(tv)], tv)); o_head.apply_gradients(zip(g[len(tv):], head.trainable_variables)); return loss


def predict(st, idx, bs=64):
    P = []
    for k in range(0, len(idx), bs):
        sub = idx[k:k + bs]; b = tb(st, sub); p = tf.nn.softmax(head(feats(b, False))).numpy(); P.append(p[st["person_valid"][sub][:, :p.shape[1]]])
    return np.concatenate(P)


def flat_labels(idx): return np.concatenate([store["label"][i][store["person_valid"][i]] for i in idx]).astype(int)


def dev_metric(y, pred):
    if a.direction == "robot": return metrics(y, pred)["macro_F1_3"]
    return float(np.mean([(pred[y == c] == c).mean() for c in (0, 1) if (y == c).any()]))


best, bad, state, t0, log = -1.0, 0, None, time.time(), []
for ep in range(1, a.epochs + 1):
    perm = rng.permutation(sp["train"]); tl = 0.0
    for k in range(0, len(perm), 32):
        sub = perm[k:k + 32]; b = tb(store, sub); y, m = lab(store, sub, b["person_valid"].shape[1]); tl += float(step(b, y, m)) * len(sub)
    f = dev_metric(flat_labels(sp["dev"]), predict(store, sp["dev"]).argmax(1)); log.append({"epoch": ep, "train_loss": tl / len(perm), "dev_metric": f}); print(f"ep {ep} loss {tl / len(perm):.4f} dev {f:.3f} {time.time() - t0:.0f}s", flush=True)
    if f > best: best, bad, state = f, 0, ([v.numpy() for v in model.variables], [v.numpy() for v in head.variables])
    else:
        bad += 1
        if bad >= a.patience: break
for v, w in zip(model.variables, state[0]): v.assign(w)
for v, w in zip(head.variables, state[1]): v.assign(w)
pt = predict(store, sp["test"]); ytest = flat_labels(sp["test"]); ph = predict(hstore, np.arange(len(hstore["robot"])))
offs = np.concatenate([[0], np.cumsum(hstore["person_valid"].sum(1))]); ph_people = ph[offs[meta.episode.values] + meta.slot.values]
run = OUT / (a.out_tag + ("" if a.direction == "robot" else "_person") + f"_s{a.seed}"); run.mkdir(exist_ok=True); np.save(run / "ft_human_probs.npy", ph_people)
if a.direction == "robot": res = {"P1_F1_3": metrics(ytest, pt.argmax(1))["macro_F1_3"], "P3_F1_3": metrics(yh, ph_people.argmax(1))["macro_F1_3"]}
else: res = {"P1_AUROC": auroc(ytest, pt[:, 1]), "P3_AUROC": auroc(yh, ph_people[:, 1])}
res |= {"best_dev": best, "epochs_run": len(log), "from": a.src, "direction": a.direction, "skeleton": a.skeleton, "head": a.head, "log": log}
if a.extra and not a.skeleton:
    xz = np.load(OUT / a.extra / "sns_test_v1.npz"); xs = {k: xz[k] for k in xz.files}; xm = pd.read_csv(OUT / a.extra / "people_robot.csv")
    if a.head:
        from cue_windows import human_head_body
        hh, _ = human_head_body(OUT / a.extra); xs["head_x"] = head_input(np.nan_to_num(hh), np.isfinite(hh))
    px = predict(xs, np.arange(len(xs["robot"]))); xo = np.concatenate([[0], np.cumsum(xs["person_valid"].sum(1))]); np.save(run / f"ft_probs_{a.extra}.npy", px[xo[xm.episode.values] + xm.slot.values])
(run / "ft_result.json").write_text(json.dumps(res, indent=1)); print({k: v for k, v in res.items() if k != "log"})
