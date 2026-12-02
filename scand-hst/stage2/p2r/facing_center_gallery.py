"""Pictures of survey people who FACE the robot (BlazePose body facing cos > 0.5 at the last body observation) and are near the camera centre (|bearing from the
robot heading| < 20 deg at the last frame), split by the survey majority label. Each tile: the SNS frame at the person's last step with a survey box, cropped
around the box (the person's box in orange, other surveyed people thin grey), with clip, person, majority label and its vote share, facing cosine, bearing, distance.
Output reports/facing_center_<notavoid|avoid>.jpg. Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; SNS_DIR=sns_native_all_filled PYTHONPATH=src:stage2 python stage2/p2r/facing_center_gallery.py"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
from pathlib import Path
_s = Path("stage2/scenario_heuristic.py").read_text(); exec(_s.split("GA, GB, GC")[0].replace("Path(__file__)", 'Path("stage2/scenario_heuristic.py").resolve()'))
import cv2
from scand_hst.sns_det_refs import frame_path
bf = np.full(N, np.nan); brg = np.zeros(N)
for i, (e, s_) in enumerate(zip(ee, ss)):
    ob = np.where(bok[e, s_])[0]
    if len(ob): j = ob[-1]; p_ = z["pos"][e, s_, j, :2]; r_ = z["robot"][e, j, :2]; bf[i] = np.cos(bb[e, s_, j] - np.arctan2(r_[1] - p_[1], r_[0] - p_[0]))
    r = z["robot"][e, -1]; d = z["pos"][e, s_, -1, :2] - r[:2]; h = r[2]
    brg[i] = np.degrees(np.arctan2(-np.sin(h) * d[0] + np.cos(h) * d[1], np.cos(h) * d[0] + np.sin(h) * d[1]))
refs = pd.read_csv("reports/sns_det/refs.csv"); refs = refs[refs.valid.astype(bool)] if "valid" in refs else refs
PA = meta[[f"pa{k}" for k in range(5)]].values
def tile(i):
    clip, person = meta["clip"].iloc[i], int(meta.person.iloc[i]); rr = refs[(refs["clip"] == clip) & (refs.person == person)]
    if not len(rr): return None
    st_ = int(rr.step.max()); q = rr[rr.step == st_].iloc[0]; img = cv2.imread(str(frame_path(clip, st_)))
    for _, o in refs[(refs["clip"] == clip) & (refs.step == st_) & (refs.person != person)].iterrows(): cv2.rectangle(img, (int(o.x0), int(o.y0)), (int(o.x1), int(o.y1)), (160, 160, 160), 1)
    cv2.rectangle(img, (int(q.x0), int(q.y0)), (int(q.x1), int(q.y1)), (0, 110, 255), 3)
    cxm, cym = (q.x0 + q.x1) / 2, (q.y0 + q.y1) / 2; hh_ = max(q.y1 - q.y0, 120) * 1.6; ww = hh_ * 4 / 3
    x0, y0 = int(np.clip(cxm - ww / 2, 0, 1280 - ww)), int(np.clip(cym - hh_ / 2, 0, 720 - hh_)); crop = img[y0:y0 + int(hh_), x0:x0 + int(ww)]
    t = cv2.resize(crop, (320, 240)); bar = np.full((62, 320, 3), 255, np.uint8)
    k = int(meta.person_action_label.iloc[i]); names = ["avoiding", "following", "overtaking", "yielding", "not considering"]   # project CLASSES order (stage2_data.CLASSES)
    lines = [f"{clip} p{person}", f"survey: {names[k]} {PA[i, k]:.0%}, avoiding {PA[i, 0]:.0%}", f"facing {bf[i]:.2f}  bearing {brg[i]:+.0f} deg  dist {dist[i]:.1f} m"]
    for n_, l in enumerate(lines): cv2.putText(bar, l, (5, 17 + 19 * n_), 0, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([t, bar])
for name, sel in (("notavoid", (bf > 0.5) & (np.abs(brg) < 20) & (y == 0)), ("avoid", (bf > 0.5) & (np.abs(brg) < 20) & (y == 1))):
    idx = np.where(sel)[0]; idx = idx[np.argsort(dist[idx])]; T = [t for t in (tile(i) for i in idx) if t is not None]
    C = 6; rows_ = [np.hstack(T[r:r + C] + [np.full_like(T[0], 255)] * (C - len(T[r:r + C]))) for r in range(0, len(T), C)]
    hdr = np.full((50, rows_[0].shape[1], 3), 255, np.uint8)
    cv2.putText(hdr, f"Survey {'NOT avoid' if name == 'notavoid' else 'AVOID'}: facing robot (body cos > 0.5) and |bearing| < 20 deg  ({len(T)} of {sel.sum()} people, sorted by distance; orange box = this person, frame = last step with a survey box)", (8, 32), 0, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(f"reports/facing_center_{name}.jpg", np.vstack([hdr] + rows_), [cv2.IMWRITE_JPEG_QUALITY, 85]); print(name, sel.sum(), "people,", len(T), "tiles")
