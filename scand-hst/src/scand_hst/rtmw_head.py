"""RESULT (checked 2026-10-30): NOT USABLE. RTMW3D ear depth carries no head-direction information: corr(dz, expected) = 0.005 against BlazePose head yaw, while dx correlates 0.82 (turn size only,
no front/back sign), and the fitted yaw is no better than a constant guess (median 14-17 deg vs 16 deg for the best constant; the fitted sign flips between fits). Do not run `apply`.
Original description follows.

Head yaw from RTMW3D ear keypoints (COCO-WholeBody idx 3 = left ear, 4 = right ear), in the camera horizontal plane, same convention as extract_pose.head_yaw_camera
(yaw = atan2(e_z, e_x) + pi/2 with e = right ear - left ear). RTMW3D decodes x in crop pixels and z on another scale, so z is rescaled by ONE global factor fitted against the
BlazePose head yaw on SNS frames (half of the clips; the other half reports the error). The sign/scale are agreement-fitted, NOT ground truth: BlazePose is itself an estimate.
Validity: both ears score >= EAR_SCORE (0.3, as chosen) for `head_yaw_ears`; `head_valid` additionally needs the existing YuNet face gate (face_visible) because RTMW3D keypoint scores
do not separate a visible face from a back-turned head (face-landmark scores are high either way).
Usage: python -m scand_hst.rtmw_head fit    -> reports/rtmw3d_head_fit.json
       python -m scand_hst.rtmw_head apply  -> v1_bulk/rec<N>/rtmw3d_head.parquet (row-aligned with camera_people.parquet)"""
import json, sys
from pathlib import Path
import numpy as np

WS = Path(__file__).resolve().parents[3]; B = WS / "datasets/scand_stars_aligned"; FIT = WS / "scand-hst/reports/rtmw3d_head_fit.json"
EAR_L, EAR_R, EAR_SCORE = 3, 4, 0.3


def cd(a, b):
    return np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)


def yaw(kp3d, sign, k):
    e = kp3d[..., EAR_R, :].astype(np.float32) - kp3d[..., EAR_L, :].astype(np.float32)
    return np.arctan2(sign * k * e[..., 2], e[..., 0]) + np.pi / 2


def fit():
    ref, ears, y3, clips = [], [], [], []
    for f in sorted((B / "v1_rtmw/sns").glob("*.npz")):
        r = np.load(f, allow_pickle=True); b = np.load(B / "v0_pilot/sns_all/features" / f.name, allow_pickle=True); p = r["present"]
        ref.append(np.stack([b["head_yaw_camera"][p], b["head_valid"][p]], 1)); ears.append(((r["score"][p][:, EAR_L] >= EAR_SCORE) & (r["score"][p][:, EAR_R] >= EAR_SCORE))); y3.append(r["kp3d"][p]); clips += [f.stem] * int(p.sum())
    ref, ears, k3, clips = np.concatenate(ref), np.concatenate(ears), np.concatenate(y3), np.array(clips)
    hv = ref[:, 1] > 0; hy = ref[:, 0]; uc = np.unique(clips); tr_c = set(np.random.default_rng(0).permutation(uc)[: len(uc) // 2]); tr = np.array([c in tr_c for c in clips])
    def search(mask):
        best = None
        for sg in (1, -1):
            for k in np.logspace(0, 3.5, 80):
                m = hv & ears & mask; e = cd(yaw(k3[m], sg, k), hy[m]).mean()
                if best is None or e < best[0]: best = (e, sg, k)
        return best
    _, sg, k = search(tr); out = {"sign": sg, "k": float(k), "fit_on": "half of SNS clips (seeded), BlazePose head yaw as reference, frames with BlazePose head_valid and both ears >= 0.3"}
    for name, m in (("train", tr), ("held_out", ~tr)):
        mm = hv & ears & m; e = np.degrees(cd(yaw(k3[mm], sg, k), hy[mm])); out[name] = {"n": int(mm.sum()), "median_err_deg": float(np.median(e)), "p90_err_deg": float(np.percentile(e, 90)), "share_within_30deg": float((e < 30).mean())}
    mm = hv & ears & ~tr; out["chance_median_err_deg"] = float(np.median(np.degrees(cd(np.random.default_rng(1).uniform(-np.pi, np.pi, mm.sum()), hy[mm]))))
    _, sg2, k2 = search(np.ones_like(tr)); out["final_sign"], out["final_k"] = sg2, float(k2)  # refit on all SNS clips for the bulk run
    FIT.write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


def apply():
    import pandas as pd
    f = json.loads(FIT.read_text()); sg, k = f["final_sign"], f["final_k"]; agree = []
    for d in sorted((B / "v1_bulk").glob("rec*")):
        if not (d / "meta_rtmw3d.json").exists(): continue
        z = np.load(d / "rtmw3d.npz"); df = pd.read_parquet(d / "camera_people.parquet")
        if not len(df) or "y0" not in df: continue
        ears = z["done"] & (z["score"][:, EAR_L] >= EAR_SCORE) & (z["score"][:, EAR_R] >= EAR_SCORE); y = np.where(ears, yaw(z["kp3d"], sg, k), np.nan).astype(np.float32)
        out = pd.DataFrame({"head_yaw_ears_rtmw3d": y, "ears_ok_rtmw3d": ears, "head_valid_rtmw3d": ears & df.face_visible.values})
        out.to_parquet(d / "rtmw3d_head.parquet", index=False)
        m = ears & df.head_valid.values
        if m.any(): agree.append(np.degrees(cd(y[m], df.head_yaw_camera.values[m])))
    a = np.concatenate(agree); print("agreement with BlazePose head yaw on all SCAND rows where both valid: n", len(a), "median", np.median(a).round(1), "p90", np.percentile(a, 90).round(1), "within30", (a < 30).mean().round(3))


if __name__ == "__main__":
    {"fit": fit, "apply": apply}[sys.argv[1]]()
