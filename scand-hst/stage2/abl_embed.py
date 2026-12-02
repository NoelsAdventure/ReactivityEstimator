"""Embed the SNS human windows with ANY ablation run (run dir drives latent size / no-ctx / no-diff). Writes <run>/human_latents.npy ([muRobot | muHuman] per person).
Usage: S2_OUT=<stage dir> SNS_DIR=sns_lidar python stage2/abl_embed.py stars|hybrid <run_dir_name>   (STARS: scand-hst venv; hybrid: source stage2/env.sh)"""
import json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from common import OUT, T
fw, run = sys.argv[1], sys.argv[2]; SD = os.environ.get("SNS_DIR", "sns_lidar"); rj = json.loads((OUT / run / "run.json").read_text())
z = np.load(OUT / SD / "sns_test_v1.npz"); store = {k: z[k] for k in z.files}; idx = np.arange(len(store["robot"]))
if fw == "stars":
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "stars/src"))
    import stars_run as S
    S.NO_DIFF = bool(rj.get("no_diff", False)); S.USE_MASK = float(rj.get("mask_aug", 0.0)) > 0; dev = torch.device("cuda:0")
    m = S.build_model(dev, latent=int(rj.get("latent", 128))); m.load_state_dict(torch.load(OUT / run / "best.pt", map_location=dev)); lat = S.latents(m, store, idx, dev)
else:
    import tensorflow as tf
    import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
    from ours.encoder.data import head_input, make_batch, scale, standardise_skel
    import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
    from ours.encoder.model import HybridVAE
    if rj.get("head") or rj.get("skeleton"):
        cf = OUT / SD / "cues.npz"; CM = os.environ.get("CUE_MODE", "none")   # none | mask (hide skeleton and head) | shuffle (cues of another person)
        if cf.exists(): cz = np.load(cf); skel_raw, hh = cz["skel"], cz["head"]
        else:
            from cue_windows import human_head_body
            hh = human_head_body(OUT / SD)[0]; skel_raw = np.load(OUT / SD / "skel_windows.npz")["skel"] if rj.get("skeleton") else None
        if CM == "shuffle":
            ee, ss = np.where(store["person_valid"]); pm = np.random.default_rng(0).permutation(len(ee)); hh = hh.copy(); hh[ee, ss] = hh[ee[pm], ss[pm]]
            if skel_raw is not None: skel_raw = skel_raw.copy(); skel_raw[ee, ss] = skel_raw[ee[pm], ss[pm]]
        if rj.get("head"): store["head_x"] = head_input(np.nan_to_num(hh), np.isfinite(hh) & (CM != "mask"))
        if rj.get("skeleton"): store["skel_x"] = standardise_skel(skel_raw) if CM != "mask" else np.full(skel_raw.shape, np.nan, np.float32)
    if rj.get("cuevec"):
        import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
        from ours.encoder.data import cue_feats10, cuevec_array, cuevec_stats
        from common import load_store
        CM2 = os.environ.get("CUE_MODE", "none"); cz2 = np.load(OUT / SD / "cues.npz"); h2, b2 = cz2["head"].copy(), cz2["body"].copy(); ee2, ss2 = np.where(store["person_valid"]); pm2 = np.random.default_rng(0).permutation(len(ee2))
        if CM2 == "shuffle": h2[ee2, ss2], b2[ee2, ss2] = h2[ee2[pm2], ss2[pm2]], b2[ee2[pm2], ss2[pm2]]
        hok2, bok2 = np.isfinite(h2) & (CM2 != "mask"), np.isfinite(b2) & (CM2 != "mask"); mu2, sd2 = cuevec_stats(load_store())
        store["cue_vec"] = cuevec_array(cue_feats10(np.nan_to_num(h2), np.nan_to_num(b2), hok2, bok2, np.nan_to_num(store["pos"]), store["robot"][:, None]), mu2, sd2, hok2.any(-1) | bok2.any(-1))
    m = HybridVAE(T=T, latent=int(rj.get("latent", 128)), robot_ctx=bool(rj.get("robot_ctx", True)), skeleton=bool(rj.get("skeleton", False)), cue_w=float(rj.get("cue_aux", 0.0)), head=bool(rj.get("head", False)), cuevec=bool(rj.get("cuevec", False))); tb = lambda i: {k: tf.constant(v) for k, v in make_batch(store, i, scale()).items()}
    m(tb(idx[:2]), training=False)
    if m.cue_head is not None: m.cue_head(tf.zeros([1, 1, int(rj.get("latent", 128))]))  # build the auxiliary head so its saved weights can load
    m.load_weights(str(OUT / run / "best.weights.h5")); out = []   # chunked: all-at-once attention OOMs on thousands of windows; per-chunk padding to the chunk's largest people count
    for c0 in range(0, len(idx), 128):
        ci = idx[c0:c0 + 128]; mu = m(tb(ci), training=False)[1][0].numpy()
        for b, i in enumerate(ci):
            n = int(store["person_valid"][i].sum()); out.append(np.concatenate([np.repeat(mu[b, :1], n, 0), mu[b, 1:1 + n]], 1))
    lat = np.concatenate(out)
sfx = "" if os.environ.get("CUE_MODE", "none") == "none" else "_cue" + os.environ["CUE_MODE"]
np.save(OUT / run / ((f"human_latents{sfx}.npy") if SD == "sns_lidar" else f"human_latents_{SD}{sfx}.npy"), lat); print(run, lat.shape, "finite", bool(np.isfinite(lat).all()))
