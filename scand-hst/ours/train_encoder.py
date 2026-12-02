"""Stage 2A `hybrid_release_m`: train the hybrid (HST backbone + robot context + STARS Gaussian decoder/loss) on released motion only,
then save frozen posterior-mean latents [muRobot | muHuman]. Same recipe as stars_run.py: AdamW lr 4.37e-4 wd 1e-4, clip 1.0, batch 32 episodes,
beta 0 -> 0.1 over 50 epochs, uniform sampling of train episodes, early stopping on dev loss (patience 20, after the ramp). Test never read.

Usage: source stage2/env.sh; CUDA_VISIBLE_DEVICES=1 python ours/train_encoder.py --seed 0
"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # scand-hst/ on the path for `ours`
import argparse, json, time
from pathlib import Path
import numpy as np, tensorflow as tf
from common import OUT, T, load_store, short_store, split_indices
from ours.encoder.data import add_cue_targets, add_cuevec, add_head, add_skeleton, make_batch, prefix_aug, scale
from ours.encoder.model import HybridVAE

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--epochs", type=int, default=300)
ap.add_argument("--bs", type=int, default=32); ap.add_argument("--lr", type=float, default=4.37e-4)
ap.add_argument("--tag", default="hybrid_release_m")
ap.add_argument("--latent", type=int, default=128); ap.add_argument("--beta-max", type=float, default=0.1); ap.add_argument("--no-robot-ctx", action="store_true"); ap.add_argument("--skeleton", action="store_true"); ap.add_argument("--head", action="store_true"); ap.add_argument("--prefix-aug", type=float, default=0.0); ap.add_argument("--cue-aux", type=float, default=0.0); ap.add_argument("--short-window", type=float, default=0.0)
ap.add_argument("--cuevec", action="store_true", help="the 10 derived cue features as a per-step encoder input")
ap.add_argument("--aci", default="none", choices=["none", "norm_h"], help="ACI-weighted forecast attention (aci_attn_tf.py; needs the T=32 forecast store): per-person radius, q0 per forecast step")
ap.add_argument("--q0-factor", type=float, default=1.0); ap.add_argument("--obs-only", action="store_true", help="pool each person's latent over observed steps only (closes the forecast path that bypasses attention)")
ap.add_argument("--cue-drop", type=float, default=0.0, help="training only: hide the skeleton and head cues of a random fraction of PEOPLE each epoch, so the encoder must work with and without them")
a = ap.parse_args()
tf.random.set_seed(a.seed); rng = np.random.default_rng(a.seed)
for g in tf.config.list_physical_devices("GPU"): tf.config.experimental.set_memory_growth(g, True)
store = add_skeleton(load_store()) if a.skeleton else load_store()
if a.head: store = add_head(store)
if a.cue_aux > 0: store = add_cue_targets(store)
if a.cuevec: store = add_cuevec(store)
sp = split_indices(store); s = scale()
run = OUT / f"{a.tag}_s{a.seed}"; run.mkdir(parents=True, exist_ok=True)
ACIQ = None; aci_info = {"aci": a.aci, "obs_only": a.obs_only}
if a.aci != "none" or a.obs_only:
    import aci_attn_tf as AT
    model = AT.GatedHybridVAE(T=T, latent=a.latent, robot_ctx=not a.no_robot_ctx, skeleton=a.skeleton, cue_w=a.cue_aux, head=a.head, cuevec=a.cuevec, obs_only=a.obs_only)
    if a.aci == "norm_h":
        assert T == 32, "--aci needs the T=32 forecast store"
        ACIQ = np.load(OUT.parent / "aci_radii_norm.npz")["q_norm"]
        _sm = json.load(open(Path(__file__).resolve().parents[1] / "reports/camhmr_aci_summary.json")); Q0H = np.array([r[0] for r in _sm["initial_radius_m"]["pooled"]]) * a.q0_factor
        aci_info.update({"q0_per_horizon_m": Q0H.round(3).tolist(), "factor": a.q0_factor, "radii_file": str(OUT.parent / "aci_radii_norm.npz"), "mapping": "each person's own radius on its forecast keys; observed keys no bias"})
else:
    model = HybridVAE(T=T, latent=a.latent, robot_ctx=not a.no_robot_ctx, skeleton=a.skeleton, cue_w=a.cue_aux, head=a.head, cuevec=a.cuevec)
def with_bias(bt, idx):
    if ACIQ is not None: bt["fc_kbias"] = AT.hybrid_kbias(ACIQ, idx, bt["agents/position"].shape[1], Q0H)
    return bt
opt = tf.keras.optimizers.AdamW(learning_rate=a.lr, weight_decay=1e-4)
tb = lambda idx: {k: tf.constant(v) for k, v in with_bias(make_batch(store, idx, s), idx).items()}
model(tb(sp["train"][:2]), training=False)  # build
n_params = sum(int(np.prod(v.shape)) for v in model.trainable_variables)

@tf.function
def step(b, beta):
    with tf.GradientTape() as t:
        (tot, rec, kl), _ = model(b, training=True, beta=beta)
    g = t.gradient(tot, model.trainable_variables)
    g, _ = tf.clip_by_global_norm(g, 1.0)
    opt.apply_gradients(zip(g, model.trainable_variables))
    return tot, rec, kl

@tf.function
def evalstep(b, beta):
    (tot, rec, kl), _ = model(b, training=False, beta=beta)
    return tot, rec, kl

def evaluate(idx, beta, bs=64):
    s_, n = np.zeros(3), 0
    for k in range(0, len(idx), bs):
        sub = idx[k:k + bs]; r = evalstep(tb(sub), beta); s_ += np.array([float(x) for x in r]) * len(sub); n += len(sub)
    return (s_ / n).tolist()

def latents(idx, bs=64):
    out = []
    for k in range(0, len(idx), bs):
        sub = idx[k:k + bs]; _, (mu, _, nv) = model(tb(sub), training=False); mu = mu.numpy()
        for b, i in enumerate(sub):
            n = int(store["person_valid"][i].sum()); out.append(np.concatenate([np.repeat(mu[b, :1], n, 0), mu[b, 1:1 + n]], 1))
    return np.concatenate(out)

log, best, bad, t0 = [], 1e9, 0, time.time()
for ep in range(1, a.epochs + 1):
    beta = tf.constant(min(a.beta_max, a.beta_max * ep / 50), tf.float32)
    perm = rng.permutation(sp["train"]); tr = np.zeros(3)
    st_ep = short_store(store, perm, rng, a.short_window) if a.short_window > 0 else store
    if a.prefix_aug > 0: st_ep = prefix_aug(st_ep, perm, rng, a.prefix_aug)  # online: random history length  # arm B1: SNS-style short windows for a fraction of training episodes
    if a.cue_drop > 0 and ("skel_x" in st_ep or "head_x" in st_ep):
        st_ep = dict(st_ep); drop = rng.random(st_ep["person_valid"].shape) < a.cue_drop
        for kk in ("skel_x", "head_x"):
            if kk in st_ep: st_ep[kk] = np.where(drop[..., None, None], np.nan, st_ep[kk]).astype(np.float32)
    tba = lambda idx: {k: tf.constant(v) for k, v in with_bias(make_batch(st_ep, idx, s), idx).items()}
    for k in range(0, len(perm), a.bs):
        sub = perm[k:k + a.bs]; r = step(tba(sub), beta); tr += np.array([float(x) for x in r]) * len(sub)
    tr /= len(perm); dv = evaluate(sp["dev"], beta)
    log.append({"epoch": ep, "beta": float(beta), "train": tr.tolist(), "dev": dv})
    print(f"ep {ep:3d} beta {float(beta):.3f} train {tr[0]:.4f} (rec {tr[1]:.4f} kl {tr[2]:.3f}) dev {dv[0]:.4f} (rec {dv[1]:.4f} kl {dv[2]:.3f}) cue {float(model.cue_last) if model.cue_last is not None else 0.0:.4f} {time.time() - t0:.0f}s", flush=True)
    if ep > 50:
        if dv[0] < best - 1e-4: best, bad = dv[0], 0; model.save_weights(str(run / "best.weights.h5"))
        else:
            bad += 1
            if bad >= 20: break
if not (run / "best.weights.h5").exists(): model.save_weights(str(run / "best.weights.h5"))
model.load_weights(str(run / "best.weights.h5"))
lat = {k: latents(sp[k]) for k in ("train", "dev", "test")}
np.savez_compressed(run / "latents.npz", **lat)
(run / "run.json").write_text(json.dumps({"run_id": a.tag, "seed": a.seed, "cuevec": a.cuevec, "motion_source": "released_stars", "params": n_params,
                                          "epochs_run": ep, "best_dev_loss": best, "log": log, "split": "controlled (recording-grouped)", "pos_scale_m": s, "latent": a.latent, "beta_max": a.beta_max, "robot_ctx": not a.no_robot_ctx, "skeleton": a.skeleton, "head": a.head, "prefix_aug": a.prefix_aug, "cue_aux": a.cue_aux, "short_window": a.short_window, "modality": "motion_plus_skeleton" if a.skeleton else "motion_only", "aci_attention": aci_info}, indent=1))
print("done", n_params, "params", {k: v.shape for k, v in lat.items()})
