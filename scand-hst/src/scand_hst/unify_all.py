"""Run the revised (jrmot_lite, refit calibration, final 1.5 deg rule) camera<->LiDAR linking on every recording with camera boxes. Fixed parameters; nothing is tuned here. Resumable (skips recordings whose
observations.parquet exists). Per recording: lidar_kf_*.parquet, links_jrmot_lite_refit_cal.parquet, observations.parquet, and a metrics row. The old-rule baseline is NOT recomputed (pilot recordings only).
Roles: tuning (25, 63, 99), pilot_eval (28, 74, 81, 106), heldout (STARS controlled-test recordings and the survey held-out recordings; processed because linking is label-free, not used for any choice), other.
Usage: OMP_NUM_THREADS=1 python -m scand_hst.unify_all [--workers 10]"""
import argparse, json, time, traceback
from multiprocessing import Pool
import numpy as np, pandas as pd
from . import unify_assoc as A, unify_cues as C, unify_lidar as L, unify_pilot as P

TUNE, EVAL = [25, 63, 99], [28, 74, 81, 106]; SNS_HELD = [33, 34, 56, 64, 68, 101, 114]


def roles():
    import sys
    sys.path.insert(0, str(A.WS / "scand-hst/stage2")); from common import load_store, split_indices
    s = load_store(); sp = split_indices(s); test = sorted({int(r) for r in s["recording"][sp["test"]]}); return {r: "heldout" for r in set(test) | set(SNS_HELD)}


def one(rec):
    t0 = time.time(); d = A.UNI / f"rec{rec}"
    try:
        if (d / "observations.parquet").exists(): return {"rec": rec, "status": "skipped_existing"}
        if not (d / "lidar_kf_states.parquet").exists(): L.run(rec)
        cam0, ks, old = A.load(rec)
        if not len(cam0) or "y0" not in cam0: return {"rec": rec, "status": "no_camera"}
        cam = cam0[(cam0.y1 - cam0.y0) >= 80]; cal = A.calibration_refit(); pairs = A.frame_candidates(rec, cam, ks, cal); links = A.link_tracks(pairs, cam); links.to_parquet(d / "links_jrmot_lite_refit_cal.parquet", index=False)
        m = P.metrics(rec, links, cam, P.traj_from_ks(ks), f"u{rec}_"); pose = dict(np.load(A.BULK / f"rec{rec}/camera_pose.npz")); obs, uid = C.build(rec, cam0, ks, links, pose, cal); obs.to_parquet(d / "observations.parquet", index=False)
        c = obs[obs.source == "camera"]; m.update({"rec": rec, "status": "ok", "camera_rows": int(len(c)), "camera_rows_linked": int((c.link_status == "linked").sum()), "lidar_states": int((obs.source == "lidar").sum()), "seconds": round(time.time() - t0, 1)}); return m
    except Exception as e: return {"rec": rec, "status": "error", "error": repr(e), "trace": traceback.format_exc()[-600:]}


def main(workers):
    rl = roles(); recs = sorted(int(p.parent.name[3:]) for p in A.BULK.glob("rec*/camera_people.parquet")); out = []
    todo = sorted(recs, key=lambda r: -(A.BULK / f"rec{r}/lidar_det.parquet").stat().st_size)  # big first for load balance
    with Pool(workers) as pool:
        for m in pool.imap_unordered(one, todo):
            out.append(m); print(m["rec"], m["status"], m.get("cam_track_coverage") and round(m["cam_track_coverage"], 2), m.get("seconds"), flush=True)
    pilot = json.loads((A.REP / "unify_pilot.json").read_text()); rows = []
    for m in out:
        if m["status"] == "skipped_existing" and str(m["rec"]) in pilot: m = {**pilot[str(m["rec"])]["jrmot_lite_refit_cal"], "rec": m["rec"], "status": "ok_from_pilot"}
        r = rl.get(m["rec"], "tuning" if m["rec"] in TUNE else "pilot_eval" if m["rec"] in EVAL else "other"); rows.append({**m, "role": r})
    (A.REP / "unify_all.json").write_text(json.dumps(sorted(rows, key=lambda x: x["rec"]), indent=1, default=float)); print("done", pd.Series([r["status"] for r in rows]).value_counts().to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=10); main(ap.parse_args().workers)
