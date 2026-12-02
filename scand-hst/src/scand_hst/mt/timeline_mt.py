"""MT estimators over time on the SAME windows as the other chat's 'Estimator over time' section (stage2/timeline_*.py, hybrid + STARS scores).

Windows: stage2a/timeline_filled/windows.csv (5,130 windows, 230 SNS survey people, t_end_ns each 0.2569 s). For every window a 2 s, 10-frame, 5 fps input is built from the
same person tracks (timeline/obs.parquet: ViTDet-H + HMR2 odom position; 'sns' rows = survey positions only), positions linearly interpolated, ENDS HELD (as the other chat's
'filled' input), neighbours = other labelled + unlabelled tracks of the clip within 10 m (5 nearest). Pose (visual cue) = HMR2 kp3d of the same detection (matched by timestamp
and position to v2_best camera_people_best rows); people/windows without HMR2 rows have no pose estimators (NaN).
Estimators: latent (target token, last observed frame) of {frozen MT traj, frozen MT + pose, fine-tuned traj, fine-tuned + pose, from-scratch traj, from-scratch + pose}
-> logistic probe (standardised, C=0.3, NOT class-balanced, so probabilities follow the base rate like the other chat's probe) trained on rule-v2 avoid labels of the
STARS-labelled windows (behaviour_windows.npz), leaving out the recording of the scored clip. MT has no robot input: these are person-only estimators.
Output: reports/timeline/mt_scores.csv; v1_mt_vit/ft_eval/behaviour_latents_all.npz.
Run: CUDA_VISIBLE_DEVICES=2 PYTHONPATH=src python -m scand_hst.mt.timeline_mt
"""
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scand_hst.mt.build_windows import N_NB, NB_RADIUS, OBS_F
from scand_hst.mt.build_windows_vit import BEST, OUT_DEFAULT, UID, pose_odom
from scand_hst.mt.eval_pose import build_input, joint_mask_for
from scand_hst.mt.finetune import BS, CKPT_ROOT, JOINTS, make_model
from scand_hst.mt.model_ext import forward_ext
from scand_hst.mt.latent_ft import run_traj_only

warnings.filterwarnings("ignore")
ROOT = CKPT_ROOT.parents[1]
S2 = BEST.parent / "v1_stage2"
GRID = np.arange(10) * 0.2
dev = "cuda:0"


def tracks():
    pp = pd.read_csv(S2 / "timeline" / "people.csv"); rec_of = dict(zip(pp["clip"], pp["recording"]))
    obs = pd.read_parquet(S2 / "timeline" / "obs.parquet"); ext = pd.read_parquet(S2 / "timeline" / "obs_extra.parquet"); ext["src"] = "hmr2"
    T = {}; raw = {}
    for kind, df in (("L", obs), ("X", ext)):
        for (clip, per), g in df.sort_values("t_ns").groupby(["clip", "person"]):
            rec = int(rec_of[clip])
            if rec not in raw:
                r = pd.read_parquet(BEST / f"rec{rec}" / "camera_people_best.parquet"); raw[rec] = (r, np.load(BEST / f"rec{rec}" / "kp.npz")["kp3d"], {t: np.where(r.t_ns.to_numpy() == t)[0] for t in r.t_ns.unique()})
            r, kp, byt = raw[rec]; pose = np.full((len(g), len(UID), 3), np.nan, np.float32)
            for i, row in enumerate(g.itertuples()):
                if row.src != "hmr2" or row.t_ns not in byt: continue
                ii = byt[row.t_ns]; d = np.hypot(r.ox.to_numpy()[ii] - row.ox, r.oy.to_numpy()[ii] - row.oy); j = d.argmin()
                if d[j] < 0.6 and not np.isnan(kp[ii[j]]).any(): pose[i] = pose_odom(kp[ii[j]][None], r.rob_a.to_numpy()[ii[j]:ii[j] + 1])[0]
            T[(kind, clip, int(per))] = dict(t=g.t_ns.to_numpy() * 1e-9, xy=g[["ox", "oy"]].to_numpy(), pose=pose, rec=rec)
    return T


def interp(tr, tg, pose=False):
    if not pose: return np.stack([np.interp(tg, tr["t"], tr["xy"][:, c]) for c in range(2)], 1).astype(np.float32)
    ok = ~np.isnan(tr["pose"]).any((1, 2))
    if not ok.any(): return np.full((len(tg), len(UID), 3), np.nan, np.float32)
    f = tr["pose"][ok].reshape(ok.sum(), -1); t = tr["t"][ok]
    return np.stack([np.interp(tg, t, f[:, c]) for c in range(f.shape[1])], 1).reshape(len(tg), len(UID), 3).astype(np.float32)


def build():
    T = tracks(); W = pd.read_csv(S2 / "stage2a" / "timeline_filled" / "windows.csv")
    by_clip = {}
    for k in T: by_clip.setdefault(k[1], []).append(k)
    n = len(W); tgt = np.full((n, 30, 2), np.nan, np.float32); nb = np.full((n, N_NB, OBS_F, 2), np.nan, np.float32)
    pt = np.full((n, OBS_F, len(UID), 3), np.nan, np.float32); pn = np.full((n, N_NB, OBS_F, len(UID), 3), np.nan, np.float32); has_pose = np.zeros(n, bool); cov = np.zeros(n, np.float32)
    for i, w in enumerate(W.itertuples()):
        tg = w.t_end_ns * 1e-9 - GRID[-1] + GRID; me = T[("L", w.clip, int(w.person))]
        tgt[i, :OBS_F] = interp(me, tg); cov[i] = float(((tg >= me["t"][0]) & (tg <= me["t"][-1])).mean())
        pt[i] = interp(me, tg, True); has_pose[i] = (~np.isnan(me["pose"]).any((1, 2))).sum() >= 3 and cov[i] >= 0.5
        cand = []
        for k in by_clip[w.clip]:
            if k == ("L", w.clip, int(w.person)): continue
            o = T[k]
            if o["t"][0] > tg[-1] or o["t"][-1] < tg[0]: continue
            xy = interp(o, tg); d = float(np.linalg.norm(xy[-1] - tgt[i, OBS_F - 1]))
            if d <= NB_RADIUS: cand.append((d, k, xy))
        cand.sort(key=lambda x: x[0])
        for q, (_, k, xy) in enumerate(cand[:N_NB]): nb[i, q] = xy; pn[i, q] = interp(T[k], tg, True)
    d = dict(target=tgt, nb_obs=nb, pose_t=pt, pose_nb=pn, k=(~np.isnan(nb[:, :, 0, 0])).sum(1)); return W, d, has_pose, cov


def lat_pose(model, d, mode, jm, uids):
    lat = np.zeros((len(d["target"]), 128), np.float32)
    for k in range(6):
        idx = np.where(d["k"] == k)[0]
        for s in range(0, len(idx), BS[k]):
            ii = idx[s:s + BS[k]]
            x, _ = build_input(d["target"][ii, :OBS_F], d["nb_obs"][ii, :k], d["pose_t"][ii], d["pose_nb"][ii, :k], mode, np.arange(len(ii)), uids=uids)
            with torch.no_grad(): _, f = forward_ext(model, torch.from_numpy(x).to(dev), torch.zeros(len(ii), 1 + k, device=dev), jm, return_feat=True)
            lat[ii] = f["last_obs"].float().cpu().numpy()
    return lat


def all_latents(d):
    L = {}
    zs = make_model("pose_local", dev); zs.eval()  # pretrained weights, full class
    L["mt_zs"] = lat_pose(zs, d, "traj_only", joint_mask_for("traj_only"), None)
    L["mt_zs_pose"] = lat_pose(zs, d, "pose_local", joint_mask_for("pose_local"), None)
    for nm, tag in (("ft", "s0"), ("scratch", "scratch_s0")):
        m = make_model("traj_only", dev); m.load_state_dict(torch.load(CKPT_ROOT / f"traj_only_{tag}" / "best.pt", map_location="cpu", weights_only=False)["model"]); m.eval()
        L[f"mt_{nm}"] = run_traj_only(m, d)
        p = make_model("pose_local", dev); p.load_state_dict(torch.load(CKPT_ROOT / f"pose_local_{tag}" / "best.pt", map_location="cpu", weights_only=False)["model"]); p.eval()
        L[f"mt_{nm}_pose"] = lat_pose(p, d, "pose_local", joint_mask_for("pose_local", JOINTS), JOINTS)
    return L


def main():
    W, d, has_pose, cov = build(); print("windows", len(W), "with pose", int(has_pose.sum()), "mean coverage", float(cov.mean()), flush=True)
    d["rec"] = np.zeros(len(W), int); Lt = all_latents(d)
    z = np.load(OUT_DEFAULT / "behaviour_windows.npz"); B = np.load(OUT_DEFAULT / "ft_eval" / "behaviour_latents.npz")
    bd = {k: z[k] for k in ("rec", "track", "target", "nb_obs", "pose_t", "pose_nb")}; bd["pose_t"] = bd["pose_t"].astype(np.float32); bd["pose_nb"] = bd["pose_nb"].astype(np.float32)
    bd["k"] = (~np.isnan(bd["nb_obs"][:, :, 0, 0])).sum(1); Lb = all_latents(bd); yp = (B["yp"] == 0).astype(int)
    np.savez_compressed(OUT_DEFAULT / "ft_eval" / "behaviour_latents_all.npz", yr=B["yr"], yp=B["yp"], **{f"b_{k}": v for k, v in Lb.items()}, **{f"t_{k}": v for k, v in Lt.items()})
    pp = pd.read_csv(S2 / "timeline" / "people.csv"); rec_of = dict(zip(pp["clip"], pp["recording"])); wrec = np.array([rec_of[c] for c in W["clip"]]); out = W.copy()
    for k in Lt:
        p = np.full(len(W), np.nan)
        for r in np.unique(wrec):
            tr = z["rec"] != r; te = wrec == r
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.3)).fit(Lb[k][tr], yp[tr]); p[te] = m.predict_proba(Lt[k][te])[:, 1]
        if k.endswith("pose"): p[~has_pose] = np.nan
        out[f"p_{k}"] = p
    out["has_pose"] = has_pose; out["coverage"] = cov
    (ROOT / "reports" / "timeline").mkdir(exist_ok=True); out.to_csv(ROOT / "reports" / "timeline" / "mt_scores.csv", index=False)
    print(out.filter(like="p_").describe().round(3).to_string())


if __name__ == "__main__":
    main()
