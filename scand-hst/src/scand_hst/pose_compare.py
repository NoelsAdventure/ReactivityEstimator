"""Compare skeletal-keypoint models on the SAME 2,683 SNS boxes / bag frames (outputs of pose_run_*.py in v1_poses/).
There is NO keypoint or orientation ground truth for SCAND, so every number is agreement or a plausibility proxy, never accuracy:
 coverage     torso (both shoulders + both hips) above the model's confidence threshold; all 17 COCO joints
 consensus    distance of a model's joint to the per-joint median of the OTHER models (needs >= 4 other models), in box-height units  (a model near the consensus is not necessarily right, but a far one disagrees with most)
 jitter       second difference of the torso centre along a person's consecutive SNS steps, box-height units (real motion included, equal for all models)
 orientation  body / head yaw from 3D joints (same formulas as extract_pose.py: left->right shoulder+hip vector, ear vector; camera horizontal plane) for models with 3D output; agreement between models and with the walking direction of moving people (speed >= 0.5 m/s, SNS positions)
 SNS yaw      the released SNS `yaw` field versus the walking direction and versus each model's body yaw
Usage: python -m scand_hst.pose_compare -> reports/pose_compare/{summary.json, summary.md}"""
import json
import numpy as np, pandas as pd
from .pose_common import OUTD, COCO17, MAP, load_refs, REPORTS, SUFFIX
from .sns_det_refs import DATA

ARR = {}
OUT = REPORTS / ("pose_compare_vitdet" if SUFFIX else "pose_compare"); MODELS = ["blaze_lite", "blaze_full", "blaze_heavy", "rtmw3d_x", "yolo11x_pose", "vitpose_plus_large", "hmr2_0b"]; THR = {"blaze33": 0.5, "wholebody133": 0.3, "coco17": 0.5, "op25_smpl44": 0.0}; THR_VIT = 0.3
J = {n: i for i, n in enumerate(COCO17)}; TORSO = [J[k] for k in ("Lsho", "Rsho", "Lhip", "Rhip")]; FACE = [J[k] for k in ("nose", "Leye", "Reye", "Lear", "Rear")]; LIMB = [J[k] for k in ("Lelb", "Relb", "Lwri", "Rwri", "Lknee", "Rknee", "Lank", "Rank")]


def wrap(a): return (a + np.pi) % (2 * np.pi) - np.pi


def fallback_keep():
    """False for the rows whose box is the SNS fallback (no ViTDet-H box at IoU >= 0.75); all True for the SNS-box run."""
    if not SUFFIX: return np.ones(2683, bool)
    return np.array([r.get("box_src") == "vitdet" for r in load_refs()])


def load():
    out = {}
    for m in MODELS:
        z = np.load(OUTD / f"{m}{SUFFIX}.npz", allow_pickle=True); lay = str(z["layout"]); idx = MAP[lay]; thr = THR_VIT if m.startswith("vitpose") else THR[lay]
        sc = np.nan_to_num(z["score"][:, idx], nan=0.0); keep = fallback_keep(); out[m] = dict(kp=z["kp2d"][:, idx], valid=(sc >= thr) & np.isfinite(z["kp2d"][:, idx, 0]) & keep[:, None], k3=z["kp3d"][:, idx], layout=lay, z=z, idx=idx)
    return out


def yaws(m3, valid):
    """body / head yaw (camera horizontal plane) from 3D joints in COCO-17 order: arrays (N,), NaN where joints invalid."""
    k = m3
    sh = (k[:, J["Rsho"]] - k[:, J["Lsho"]]) + (k[:, J["Rhip"]] - k[:, J["Lhip"]]); ok_b = valid[:, TORSO].all(1); body = np.where(ok_b, np.arctan2(sh[:, 2], sh[:, 0]) + np.pi / 2, np.nan)
    e = k[:, J["Rear"]] - k[:, J["Lear"]]; ok_h = valid[:, [J["Lear"], J["Rear"]]].all(1); head = np.where(ok_h, np.arctan2(e[:, 2], e[:, 0]) + np.pi / 2, np.nan); return body, head


def main():
    OUT.mkdir(exist_ok=True); refs = load_refs(); N = len(refs); H = np.array([r["y1"] - r["y0"] for r in refs]); M = load(); res = {"n_person_frames": N, "models": MODELS, "thresholds": {"blaze33": 0.5, "wholebody133": 0.3, "coco17": 0.5, "vitpose": THR_VIT, "hmr2": "none (always)"}}
    res["coverage"] = {m: dict(torso=float(M[m]["valid"][:, TORSO].all(1).mean()), all17=float(M[m]["valid"].all(1).mean()), joints_valid_mean=float(M[m]["valid"].mean())) for m in MODELS}
    # consensus: leave-one-out median of the other models' joints
    K = np.stack([M[m]["kp"] for m in MODELS], 0); V = np.stack([M[m]["valid"] for m in MODELS], 0); Kn = np.where(V[..., None], K, np.nan); res["consensus"] = {}
    for a, m in enumerate(MODELS):
        others = np.delete(Kn, a, 0); cnt = np.isfinite(others[..., 0]).sum(0); med = np.nanmedian(others, 0); d = np.linalg.norm(Kn[a] - med, axis=-1) / H[:, None]; d = np.where((cnt >= 4) & V[a], d, np.nan)
        f = lambda cols: dict(median=float(np.nanmedian(d[:, cols])), p90=float(np.nanpercentile(d[:, cols], 90)), n=int(np.isfinite(d[:, cols]).sum()))
        res["consensus"][m] = dict(all=f(list(range(17))), torso=f(TORSO), face=f(FACE), limbs=f(LIMB))
    pair = {}
    for a in MODELS:
        for b in MODELS:
            if a < b:
                both = M[a]["valid"] & M[b]["valid"]; d = np.linalg.norm(M[a]["kp"] - M[b]["kp"], axis=-1) / H[:, None]; d = np.where(both, d, np.nan); pair[f"{a}|{b}"] = float(np.nanmedian(d))
    res["pairwise_median_box_height"] = pair
    # jitter along consecutive steps
    key = pd.DataFrame([(r["clip"], r["tid"], r["step"]) for r in refs], columns=["clip", "tid", "step"]); key["i"] = np.arange(N); res["jitter"] = {}
    triples = []
    for (c, t), g in key.groupby(["clip", "tid"]):
        g = g.sort_values("step"); st = g.step.values; ii = g.i.values
        for q in range(1, len(g) - 1):
            if st[q] - st[q - 1] == 1 and st[q + 1] - st[q] == 1: triples.append((ii[q - 1], ii[q], ii[q + 1]))
    T = np.array(triples)
    for m in MODELS:
        v = M[m]["valid"][:, TORSO].all(1); c = np.nanmean(M[m]["kp"][:, TORSO], 1); ok = v[T].all(1); d = np.linalg.norm(c[T[:, 0]] - 2 * c[T[:, 1]] + c[T[:, 2]], axis=-1) / H[T[:, 1]]; res["jitter"][m] = dict(median=float(np.median(d[ok])), mean=float(np.mean(d[ok])), n=int(ok.sum()))
    res["jitter_triples_total"] = int(len(T))
    # orientation from 3D joints
    obs = pd.read_csv(REPORTS / "sns_pos/observations.csv")[["clip", "tid", "step", "t_ns", "sns_x", "sns_y", "rel_yaw"]]; df = key.merge(obs, on=["clip", "tid", "step"], how="left"); yawsns = {}
    for d_ in sorted((DATA / "prompts").iterdir()):
        f = d_ / f"{d_.name}_localized_obj_coords.json"
        if f.exists():
            L = json.loads(f.read_text())
            for tid, tr in L["track_id_to_object_trajectory"].items():
                for e in tr: yawsns[(d_.name, int(tid), int(e["timestep"]))] = float(e["yaw"])
    df["sns_yaw"] = [yawsns.get((c, t, s), np.nan) for c, t, s in zip(df["clip"], df.tid, df.step)]
    # walking direction (clip frame) from SNS positions, central difference over the person's neighbouring steps
    mv = np.full(N, np.nan); sp = np.full(N, np.nan)
    for (c, t), g in df.groupby(["clip", "tid"]):
        g = g.sort_values("step")
        for q in range(len(g)):
            a_, b_ = max(q - 1, 0), min(q + 1, len(g) - 1)
            if b_ > a_:
                dt = (g.t_ns.iloc[b_] - g.t_ns.iloc[a_]) / 1e9; dx, dy = g.sns_x.iloc[b_] - g.sns_x.iloc[a_], g.sns_y.iloc[b_] - g.sns_y.iloc[a_]
                if dt > 0: sp[g.i.iloc[q]] = np.hypot(dx, dy) / dt; mv[g.i.iloc[q]] = np.arctan2(dy, dx)
    moving = sp >= 0.5; rel = df.rel_yaw.values; res["moving_person_frames"] = int(moving.sum())
    res["sns_yaw_vs_walking"] = dict(median_abs_deg=float(np.degrees(np.nanmedian(np.abs(wrap(df.sns_yaw.values - mv))[moving]))), within30=float(np.nanmean((np.abs(wrap(df.sns_yaw.values - mv)) < np.radians(30))[moving])), n=int((moving & np.isfinite(df.sns_yaw.values)).sum()))
    body, head = {}, {}
    for m in MODELS:
        if M[m]["layout"] in ("blaze33", "wholebody133", "op25_smpl44"): body[m], head[m] = yaws(M[m]["k3"], M[m]["valid"])
    res["orientation"] = {}; psi2clip = lambda a: wrap(a - np.pi / 2 + rel)   # camera yaw -> robot angle -> clip frame
    for m in body:
        out = {}
        for nm, y in (("body", body[m]), ("head", head[m])):
            yc = psi2clip(y); e = wrap(yc - mv); ok = moving & np.isfinite(e); ax = np.abs(wrap(2 * e)) / 2   # axis error (front/back ignored)
            out[nm] = dict(valid=float(np.isfinite(y).mean()), n_moving=int(ok.sum()), median_abs_deg=float(np.degrees(np.median(np.abs(e[ok])))) if ok.any() else None, within45=float((np.abs(e[ok]) < np.radians(45)).mean()) if ok.any() else None, axis_median_deg=float(np.degrees(np.median(ax[ok]))) if ok.any() else None, flipped_share=float((np.abs(e[ok]) > np.pi / 2).mean()) if ok.any() else None)
            e2 = wrap(yc - df.sns_yaw.values); ok2 = np.isfinite(e2); out[nm]["vs_sns_yaw_median_abs_deg"] = float(np.degrees(np.median(np.abs(e2[ok2])))) if ok2.any() else None
        res["orientation"][m] = out
    res["orientation_pairwise_body"] = {}; res["orientation_pairwise_head"] = {}
    for key_, src in (("orientation_pairwise_body", body), ("orientation_pairwise_head", head)):
        for a in src:
            for b in src:
                if a < b: e = np.abs(wrap(src[a] - src[b])); e = e[np.isfinite(e)]; res[key_][f"{a}|{b}"] = dict(median_deg=float(np.degrees(np.median(e))), within30=float((e < np.radians(30)).mean()), n=int(len(e)))
    # HMR2 SMPL rotation: find which model axis / offset reproduces the joint-based body yaw (self-consistency), then use it for body and head
    z = M["hmr2_0b"]["z"]; Rg, Rh = z["global_orient"], z["head_rot"]; best = None; ev = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float); ref = body["hmr2_0b"]
    for k_, e_ in enumerate(ev):
        f_ = Rg @ e_; y_ = np.arctan2(f_[:, 2], f_[:, 0])
        for off in (0, np.pi / 2, -np.pi / 2, np.pi):
            err = np.abs(wrap(y_ + off - ref)); err = err[np.isfinite(err)]
            if len(err) and (best is None or np.median(err) < best[0]): best = (float(np.median(err)), k_, off)
    k_, off = best[1], best[2]; ysb = np.arctan2((Rg @ ev[k_])[:, 2], (Rg @ ev[k_])[:, 0]) + off; ysh = np.arctan2((Rh @ ev[k_])[:, 2], (Rh @ ev[k_])[:, 0]) + off
    res["hmr2_smpl_rotation"] = dict(axis=ev[k_].tolist(), offset_rad=float(off), median_abs_deg_vs_joint_body_yaw=float(np.degrees(best[0])), note="axis/offset chosen on this same data to match the joint-based body yaw (convention check, not an accuracy measure)")
    for nm, y in (("smpl_global_orient_body", ysb), ("smpl_head_rot_head", ysh)):
        yc = psi2clip(y); e = wrap(yc - mv); ok = moving & np.isfinite(e); e2 = wrap(yc - df.sns_yaw.values); res["hmr2_smpl_rotation"][nm] = dict(median_abs_deg_vs_walking=float(np.degrees(np.median(np.abs(e[ok])))), within45=float((np.abs(e[ok]) < np.radians(45)).mean()), median_abs_deg_vs_sns_yaw=float(np.degrees(np.nanmedian(np.abs(e2)))))
    ARR.update(mv=mv, rel=rel, moving=moving, body=body, head=head, ysb=ysb, ysh=ysh, df=df, psi2clip=psi2clip)
    (OUT / "summary.json").write_text(json.dumps(res, indent=1)); print(json.dumps({k: res[k] for k in ("coverage", "jitter", "sns_yaw_vs_walking", "hmr2_smpl_rotation", "moving_person_frames")}, indent=1)); return res


if __name__ == "__main__": main()
