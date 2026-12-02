"""Blind human-review set for camera <-> LiDAR links (same idea as verify_set.py for STARS matches). Evaluation recordings only (28, 74, 81, 106); sampling is seeded and uses no action labels.
Item kinds (never shown on the card; kept in reports/unify_review_key.json):
  new_only      linked by the revised method, not linked by the old rule
  both_agree    linked by both, and the two LiDAR tracks are the same person (median separation < 1 m at the matched frames)
  both_differ   linked by both, but to different people (median separation >= 1.5 m)
  rejected      passed the support tests but failed only the 1.5-deg residual rule (so NOT a link in the final method)
  decoy         a camera track shown with a different nearby LiDAR person (>= 1.5 m away at both frames, within 12 deg of the box bearing), so the reviewer's catch rate on known-wrong items is measurable
Each card: two moments (>= 1 s apart where possible) cropped around the claimed camera box (green) and the claimed projected LiDAR person (magenta); other camera boxes grey, other LiDAR persons light blue.
Usage: python -m scand_hst.unify_review_set [--seed 1]  -> reports/unify_review/*.jpg, reports/unify_review_key.json"""
import argparse, json
import cv2, numpy as np, pandas as pd
from . import unify_assoc as A
from .unify_render import read_frames
from .calib_k import K

REP = A.REP; OUTD = REP / "unify_review"; RECS = [28, 74, 81, 106]; QUOTA = {"new_only": 16, "both_agree": 8, "both_differ": 8, "rejected": 10, "decoy": 10}; TW, TH = 480, 360


def state_at(ks_by_track, rec, track, t, max_age=0.25):
    g = ks_by_track.get(track)
    if g is None: return None
    j = np.searchsorted(g.t_ns.values, t, side="right") - 1
    if j < 0 or (t - g.t_ns.values[j]) / 1e9 > max_age: return None
    r = g.iloc[j]; dt = (t - r.t_ns) / 1e9; xo, yo = r.x_odom + r.vx * dt, r.y_odom + r.vy * dt; return A.to_robot(rec, t, xo, yo)


def proj_box(cal, xr, yr):
    dx, dy = cal[3], cal[4]; xc, yc = xr - dx, yr - dy
    if xc < 0.6: return None
    u, v0, _ = A.project_pts(tuple(cal[:3]), np.array([xc]), np.array([yc]), 0.0); _, v1, _ = A.project_pts(tuple(cal[:3]), np.array([xc]), np.array([yc]), 1.7); w = 0.3 * K["fx"] / xc
    return (float(u[0] - w), float(v1[0]), float(u[0] + w), float(v0[0]))


def candidates(rec, cal):
    cam0, ks, old = A.load(rec); cam = cam0[(cam0.y1 - cam0.y0) >= 80]; elig = cam.groupby("track").size(); elig = set(elig[elig >= 10].index); d = A.UNI / f"rec{rec}"
    new = pd.read_parquet(d / "links_jrmot_lite_refit_cal.parquet"); base = pd.read_parquet(d / "links_baseline.parquet"); pairs = A.frame_candidates(rec, cam, ks, cal)
    nl = new[(new.status == "linked") & new.cam_track.isin(elig)]; loose = A.link_tracks(pairs, cam, max_dtheta=99.0); ll = loose[(loose.status == "linked") & loose.cam_track.isin(elig)]
    key = lambda df: set(zip(df.cam_track.astype(int), df.lidar_track.astype(int))); rej = ll[~pd.Series(list(zip(ll.cam_track.astype(int), ll.lidar_track.astype(int))), index=ll.index).isin(key(nl))]
    bl = {int(r.cam_track): int(r.lidar_track) for r in base[base.status == "linked"].itertuples()}; ks_by = {int(t): g.sort_values("t_ns") for t, g in ks.groupby("kf_track")}
    old_by = {int(t): g.sort_values("t_ns") for t, g in old.groupby("trk")}; camt = cam.groupby("track")
    rows = []
    def frames(c, l):
        m = pairs[(pairs.cam_track == c) & (pairs.lidar_track == l) & pairs.matched].sort_values("frame"); 
        if len(m) < 2: return None
        fa = m.iloc[int(0.2 * (len(m) - 1))]; fb = m.iloc[int(0.8 * (len(m) - 1))]
        for k in range(len(m) - 1, -1, -1):
            if (m.iloc[k].t_ns - fa.t_ns) / 1e9 >= 1.0: fb = m.iloc[k]; break
        return fa, fb
    for r in nl.itertuples():
        c, l = int(r.cam_track), int(r.lidar_track); fr = frames(c, l)
        if fr is None: continue
        kind = "new_only"
        if c in bl:
            og = old_by.get(bl[c]); dist = []
            for f in fr:
                s = state_at(ks_by, rec, l, f.t_ns); 
                if og is None or s is None: continue
                j = np.searchsorted(og.t_ns.values, f.t_ns); j = min(max(j, 0), len(og) - 1)
                if abs(og.t_ns.values[j] - f.t_ns) > 0.3e9: continue
                p = A.to_robot(rec, f.t_ns, og.ox.values[j], og.oy.values[j]); dist.append(np.hypot(p[0] - s[0], p[1] - s[1]))
            if not dist: continue
            kind = "both_agree" if np.median(dist) < 1.0 else ("both_differ" if np.median(dist) >= 1.5 else None)
        if kind: rows.append({"rec": rec, "kind": kind, "cam_track": c, "lidar_track": l, "fa": fr[0], "fb": fr[1], "n_match": int(r.n_match), "match_frac": float(r.match_frac), "mean_abs_dtheta_deg": float(r.mean_abs_dtheta_deg)})
    for r in rej.itertuples():
        c, l = int(r.cam_track), int(r.lidar_track); fr = frames(c, l)
        if fr is not None: rows.append({"rec": rec, "kind": "rejected", "cam_track": c, "lidar_track": l, "fa": fr[0], "fb": fr[1], "n_match": int(r.n_match), "match_frac": float(r.match_frac), "mean_abs_dtheta_deg": float(r.mean_abs_dtheta_deg)})
    # decoys: built from linked camera tracks, with a different person at both frames
    for r in nl.itertuples():
        c, l = int(r.cam_track), int(r.lidar_track); fr = frames(c, l)
        if fr is None: continue
        cb = []
        for f in fr: g = cam[(cam.track == c) & (cam.frame == f.frame)].iloc[0]; cb.append(((g.x0 + g.x1) / 2, g))
        best = None
        for l2, g2 in ks_by.items():
            if l2 == l: continue
            s = [state_at(ks_by, rec, l2, f.t_ns) for f in fr]; s0 = [state_at(ks_by, rec, l, f.t_ns) for f in fr]
            if any(x is None for x in s) or any(x is None for x in s0): continue
            sep = min(np.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(s, s0)); bd = []
            for (uc, g), a in zip(cb, s):
                cx, cy = A.backproject(tuple(cal[:3]), np.array([uc]), np.array([K["cy"] + 150.0])); bd.append(abs(np.rad2deg(A.wrap(np.arctan2(cy[0], cx[0]) - np.arctan2(a[1] - cal[4], a[0] - cal[3])))))
            if sep >= 1.5 and max(bd) <= 12.0 and all(x[0] > 1.0 for x in s) and (best is None or max(bd) < best[0]): best = (max(bd), l2)
        if best: rows.append({"rec": rec, "kind": "decoy", "cam_track": c, "lidar_track": best[1], "true_lidar_track": l, "fa": fr[0], "fb": fr[1], "n_match": 0, "match_frac": 0.0, "mean_abs_dtheta_deg": best[0]})
    return rows, (cam, ks, ks_by, cal)


def sample(allrows, seed):
    rng = np.random.default_rng(seed); df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("fa", "fb")} for r in allrows]); df["i"] = range(len(df)); chosen = []; used_cam = set()
    for kind, q in QUOTA.items():
        sub = df[df.kind == kind].sample(frac=1.0, random_state=int(rng.integers(1 << 30))); order = []; bucket = {r: list(g.index) for r, g in sub.groupby("rec")}
        while any(bucket.values()):
            for r in list(bucket):
                if bucket[r]: order.append(bucket[r].pop(0))
        n = 0
        for ix in order:
            row = sub.loc[ix]; k = (int(row.rec), int(row.cam_track))
            if k in used_cam: continue
            used_cam.add(k); chosen.append(int(row.i)); n += 1
            if n >= q: break
    return [allrows[i] for i in chosen]


def draw_tile(img, f, claimed_lid_xy, cam, ks_by, rec, cal, other_lid):
    h, w = img.shape[:2]; g = f.cg; x0, y0, x1, y1 = g.x0, g.y0, g.x1, g.y1; lb = proj_box(cal, *claimed_lid_xy); ux0, uy0, ux1, uy1 = (min(x0, lb[0]), min(y0, lb[1]), max(x1, lb[2]), max(y1, lb[3])) if lb else (x0, y0, x1, y1)
    W = max(1.4 * (ux1 - ux0), 1.4 * (uy1 - uy0) * 4 / 3, 320.0); W = min(W, 960.0); Hh = W * 0.75; cx, cy = (ux0 + ux1) / 2, (uy0 + uy1) / 2; X0 = int(np.clip(cx - W / 2, 0, w - W)); Y0 = int(np.clip(cy - Hh / 2, 0, h - Hh)); out = img.copy()
    for o in f.other_cam.itertuples(): cv2.rectangle(out, (int(o.x0), int(o.y0)), (int(o.x1), int(o.y1)), (150, 150, 150), 1)
    for b in other_lid:
        if b: cv2.rectangle(out, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (230, 200, 120), 1)
    cv2.rectangle(out, (int(x0), int(y0)), (int(x1), int(y1)), (60, 190, 60), 3)
    if lb: cv2.rectangle(out, (int(lb[0]), int(lb[1])), (int(lb[2]), int(lb[3])), (200, 40, 220), 3)
    tile = out[Y0:int(Y0 + Hh), X0:int(X0 + W)]; return cv2.resize(tile, (TW, TH), interpolation=cv2.INTER_AREA)


QUOTA2 = {"rejected_a": 12, "rejected_b": 12, "rejected_c": 10, "new_only": 5, "both_agree": 3, "decoy": 10}   # second review: links that fail only the 1.5-degree rule, by how far off (a: 1.5-2.0, b: 2.0-3.0, c: 3.0 and more), plus controls
TUNING_RECS = [25, 63, 99]


def band(r):
    d = r["mean_abs_dtheta_deg"]; return "rejected_a" if d < 2.0 else ("rejected_b" if d < 3.0 else "rejected_c")


def main(seed=1, recs=None, tag=""):
    global RECS, OUTD, QUOTA
    RECS = recs or RECS; OUTD = REP / f"unify_review{tag}"
    if tag: QUOTA = QUOTA2
    cal = A.calibration_refit(); allrows = []; ctx = {}
    for rec in RECS:
        rows, c = candidates(rec, cal)
        if tag:
            for r in rows:
                if r["kind"] == "rejected": r["kind"] = band(r)
        allrows += rows; ctx[rec] = c; print(rec, pd.Series([r["kind"] for r in rows]).value_counts().to_dict(), flush=True)
    chosen = sample(allrows, seed); OUTD.mkdir(exist_ok=True); key = []
    for rec in RECS:
        items = [r for r in chosen if r["rec"] == rec]
        if not items: continue
        cam, ks, ks_by, cal = ctx[rec]; cam0 = pd.read_parquet(A.BULK / f"rec{rec}/camera_people.parquet"); fr2msg = cam0.groupby("frame").img_msg.first(); want = set()
        for r in items: want |= {int(fr2msg[r["fa"].frame]), int(fr2msg[r["fb"].frame])}
        imgs = read_frames(rec, want)
        for r in items:
            tiles = []
            for lab, f in (("A", r["fa"]), ("B", r["fb"])):
                fcam = cam[cam.frame == f.frame]; g = fcam[fcam.track == r["cam_track"]].iloc[0]; others = fcam[fcam.track != r["cam_track"]]
                s = state_at(ks_by, rec, r["lidar_track"], f.t_ns)
                if s is None: s = (f.xr, f.yr)
                others_l = [proj_box(cal, *state_at(ks_by, rec, l2, f.t_ns)) for l2 in list(ks_by) if l2 != r["lidar_track"] and (state_at(ks_by, rec, l2, f.t_ns) is not None) and 0.6 < state_at(ks_by, rec, l2, f.t_ns)[0] < 30][:40]
                class F: pass
                ff = F(); ff.cg = g; ff.other_cam = others; t = draw_tile(imgs[int(fr2msg[f.frame])], ff, s, cam, ks_by, rec, cal, others_l)
                cv2.putText(t, f"frame {lab}  t={(f.t_ns - cam.t_ns.min()) / 1e9:.1f}s", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2); tiles.append(t)
            iid = f"{rec}_c{r['cam_track']}_L{r['lidar_track']}"; cv2.imwrite(str(OUTD / f"{iid}.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 80])
            key.append({"id": iid, "rec": rec, "kind": r["kind"], "cam_track": r["cam_track"], "lidar_track": r["lidar_track"], "true_lidar_track": r.get("true_lidar_track"), "n_match": r["n_match"], "match_frac": r["match_frac"], "mean_abs_dtheta_deg": r["mean_abs_dtheta_deg"]})
    rng = np.random.default_rng(seed); order = rng.permutation(len(key)); key = [key[i] for i in order]
    (REP / f"unify_review{tag}_key.json").write_text(json.dumps(key, indent=1)); print("items", len(key), pd.Series([k["kind"] for k in key]).value_counts().to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--tag", default=""); ap.add_argument("--tuning", action="store_true", help="sample from the tuning recordings (25, 63, 99) with the band quotas"); a = ap.parse_args(); main(a.seed, TUNING_RECS if a.tuning else None, a.tag)
