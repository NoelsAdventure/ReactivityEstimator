"""Straight vs not-straight walking from the FULL camera track (not only the 2.3 s labelled clip), for all 399 survey people.
Track: identity = v1 ByteTrack id linked to the survey person (sns_box_link.csv, truth); position = v2_best ViTDet-H + HMR2 box on the same image (IoU >= 0.5),
pelvis ground point + 0.22 m forward, odom frame (same rule as timeline_link.py); truncated-bottom boxes and > 30 m dropped. People with < 3 linked
observations or no linked track are 'no full track'.
Path: resampled every 0.25 s (linear, no interpolation across gaps > 1 s; the longest gap-free piece containing / nearest the clip is kept), smoothed with a
1 s moving average (HMR2 positions jitter ~0.15 m). Measures on that piece: duration, net displacement, straightness = net / path length, max lateral
deviation from the start-end chord, heading change between the first and last 1.5 s. Two windows: the whole piece, and the clip +-3 s.
Classes: 'moved < 1 m' (net displacement < 1 m); 'straight' (max lateral deviation < 0.4 m and heading change < 20 deg); 'not straight' otherwise.
Output reports/full_track_straightness.{csv,json}; also writes v1_stage2/timeline_all399/obs.parquet (the linked tracks).
Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; SNS_DIR=sns_native_all_filled PYTHONPATH=src:stage2 python stage2/full_track_straightness.py"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "stage2"); sys.path.insert(0, "src")
from scand_hst import match_core as mc
from common import WS
from timeline_link import iou, FWD, MAX_RANGE, IOU
B = WS / "datasets/scand_stars_aligned"; OD = B / "v1_stage2/timeline_all399"; OD.mkdir(exist_ok=True, parents=True)
m = pd.read_csv(B / "v1_stage2/stage2a/sns_native_all_filled/people.csv"); lk = pd.read_csv(B / "v1_stage2b/stage2b/sns_box_link.csv")[["clip", "person", "truth"]]
m = m.merge(lk, on=["clip", "person"], how="left"); assert len(m) == 399
if (OD / "obs.parquet").exists(): obs = pd.read_parquet(OD / "obs.parquet")
else:
    obs = []; v1c = {}; v2c = {}
    for q in m.itertuples():
        if not np.isfinite(q.truth): continue
        rec = int(q.recording)
        if rec not in v1c: v1c[rec] = pd.read_parquet(mc.BULK / f"rec{rec}/camera_people.parquet"); v2c[rec] = pd.read_parquet(B / f"v2_best/rec{rec}/camera_people_best.parquet")
        tr = v1c[rec][v1c[rec].track == int(q.truth)].sort_values("t_ns"); v2 = v2c[rec]; rows = []
        for o in tr.itertuples():
            if o.truncated_bottom: continue
            cand = v2[v2.t_ns == o.t_ns]
            if len(cand) == 0: continue
            ii = iou(np.array([o.x0, o.y0, o.x1, o.y1]), cand[["x0", "y0", "x1", "y1"]].values); j = int(np.argmax(ii))
            if ii[j] < IOU: continue
            r = cand.iloc[j]; fx, fy = r.rx + FWD, r.ry
            if np.hypot(fx, fy) > MAX_RANGE: continue
            rows.append((o.t_ns, r.rob_x + np.cos(r.rob_a) * fx - np.sin(r.rob_a) * fy, r.rob_y + np.sin(r.rob_a) * fx + np.cos(r.rob_a) * fy))
        if len(rows) >= 3: d = pd.DataFrame(rows, columns=["t_ns", "ox", "oy"]); d["clip"] = q.clip; d["person"] = q.person; obs.append(d)
    obs = pd.concat(obs, ignore_index=True); obs.to_parquet(OD / "obs.parquet")
CT = {c: np.load(B / f"v0_pilot/sns_all/features/{c}.npz", allow_pickle=True)["bag_ns"].astype(np.int64)[[0, 9]] for c in m["clip"].unique()}
G = {k: d.sort_values("t_ns") for k, d in obs.groupby(["clip", "person"])}
def measures(t, xy):
    if len(t) < 5: return None
    net = np.linalg.norm(xy[-1] - xy[0]); L = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum(); ch = xy[-1] - xy[0]
    lat = np.abs((xy[:, 0] - xy[0, 0]) * ch[1] - (xy[:, 1] - xy[0, 1]) * ch[0]) / (net + 1e-9) if net > 0.3 else np.zeros(len(t))
    k = max(1, int(round(1.5 / 0.25))); a1 = xy[min(k, len(xy) - 1)] - xy[0]; a2 = xy[-1] - xy[max(len(xy) - 1 - k, 0)]
    turn = np.degrees(np.arccos(np.clip(a1 @ a2 / (np.linalg.norm(a1) * np.linalg.norm(a2) + 1e-9), -1, 1))) if min(np.linalg.norm(a1), np.linalg.norm(a2)) > 0.2 else np.nan
    cls = "moved < 1 m" if net < 1.0 else ("straight" if (lat.max() < 0.4 and (np.isnan(turn) or turn < 20)) else "not straight")
    return dict(dur=t[-1] - t[0], net=net, straightness=net / L if L > 0 else np.nan, max_lat=lat.max(), turn=turn, cls=cls)
rows = []
for q in m.itertuples():
    r = dict(clip=q.clip, person=q.person, avoid=int(q.person_action_label == 0), pa0=q.pa0)
    g = G.get((q.clip, q.person))
    if g is None: r.update(cls_full="no full track", cls_pm3="no full track"); rows.append(r); continue
    t = (g.t_ns.values - CT[q.clip][0]) * 1e-9; tg = np.arange(np.ceil(t[0] / 0.25) * 0.25, t[-1] + 1e-9, 0.25)
    j = np.searchsorted(t, tg).clip(1, len(t) - 1); okg = (t[j] - t[j - 1]) <= 1.0
    xy = np.stack([np.interp(tg, t, g.ox.values), np.interp(tg, t, g.oy.values)], 1)
    # longest gap-free piece containing (or nearest) the clip
    br = np.where(~okg)[0]; seg = np.split(np.arange(len(tg)), br); c_mid = (CT[q.clip][1] - CT[q.clip][0]) * 0.5e-9
    seg = [s_ for s_ in seg if len(s_)]; s_ = min(seg, key=lambda s_: 0 if tg[s_[0]] <= c_mid <= tg[s_[-1]] else min(abs(tg[s_[0]] - c_mid), abs(tg[s_[-1]] - c_mid)) + 1)
    tt, pp = tg[s_], xy[s_]; w = 4
    if len(pp) >= 2 * w + 1: pp = np.stack([np.convolve(pp[:, d], np.ones(w) / w, mode="same") for d in (0, 1)], 1)[w // 2: -w // 2]; tt = tt[w // 2: -w // 2]
    for name, sel in (("full", np.ones(len(tt), bool)), ("pm3", (tt >= -3) & (tt <= c_mid * 2 + 3))):
        M = measures(tt[sel], pp[sel]) if sel.sum() else None
        if M is None: r[f"cls_{name}"] = "track too short"
        else: r.update({f"{k}_{name}": v for k, v in M.items()}); r[f"cls_{name}"] = M["cls"]
    rows.append(r)
T = pd.DataFrame(rows); T.to_csv("reports/full_track_straightness.csv", index=False)
out = {}
for name in ("full", "pm3"):
    print(f"\n== window: {'whole gap-free track piece' if name == 'full' else 'labelled clip +-3 s'}")
    if name == "full": print("   track duration (s) median / p90:", np.nanmedian(T.dur_full).round(1), np.nanpercentile(T.dur_full.dropna(), 90).round(1))
    out[name] = {}
    for c in ("straight", "not straight", "moved < 1 m", "track too short", "no full track"):
        k = T[f"cls_{name}"] == c; out[name][c] = [int(T.avoid[k].sum()), int(k.sum())]
        print(f"   {c:16s} {int(T.avoid[k].sum()):2d}/{int(k.sum()):3d} avoid" + (f" = {T.avoid[k].mean():.0%}" if k.sum() else ""))
json.dump(out, open("reports/full_track_straightness.json", "w"), indent=1)
