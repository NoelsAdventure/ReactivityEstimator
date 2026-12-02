"""Head / body yaw cues for the 2B lidar people, rotated from the CAMERA frame into the window frame, and a check of the convention against how people move.
Source: v1_match/person_frame_alignment.parquet (BlazePose-derived head_yaw_camera / body_yaw_camera, camera horizontal plane; psi = angle of the forward vector from camera +x (image right)
toward camera +z (away from the camera)). Robot frame (x forward, y left): forward vector (cos psi, sin psi)_(x_right,z_depth) -> (sin psi, -cos psi)_(x_fwd,y_left), i.e. theta_robot = psi - pi/2
(the fitted camera yaw is -0.5 deg, so camera and robot axes are taken as aligned). Window frame = robot frame at row 0, so add the robot heading at that row: theta_window = theta_robot + robot_heading[row].
Convention check: for people moving >= 0.6 m over +-2 rows, theta_window of the BODY should point along the lidar heading (or flip by pi, since left/right of a person seen from behind is guessed).
Writes datasets/.../v1_stage2b/cues_lidar.npz {head [N,21,20] window-frame yaw, body, head_ok, body_ok, head_cam, body_cam} and reports/cue_convention.json."""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from common import WS
B = WS / "datasets/scand_stars_aligned"
SD = os.environ.get("CUE_DIR", "v1_stage2b"); ONAME = "cues_lidar.npz" if SD == "v1_stage2b" else "cues_released.npz"; JNAME = "cue_convention.json" if SD == "v1_stage2b" else f"cue_convention_{SD}.json"
st = dict(np.load(B / SD / "stage2_v1.npz")); pfa = pd.read_parquet(B / "v1_match/person_frame_alignment.parquet", columns=["episode", "person", "row", "head_valid", "body_valid", "head_yaw_camera", "body_yaw_camera"])
pfa["person"] = pfa.person.astype(int); key = {(e, p): g.sort_values("row") for (e, p), g in pfa.groupby(["episode", "person"])}
N = len(st["episode"]); shp = (N, 21, 20)
hc, bc = np.full(shp, np.nan, np.float32), np.full(shp, np.nan, np.float32); hok, bok = np.zeros(shp, bool), np.zeros(shp, bool); miss = 0
for i, e in enumerate(st["episode"]):
    for j in np.where(st["person_valid"][i])[0]:
        g = key.get((str(e), int(st["person_id"][i, j])))
        if g is None or len(g) != 20: miss += 1; continue
        hok[i, j] = g.head_valid.values.astype(bool); bok[i, j] = g.body_valid.values.astype(bool); hc[i, j] = g.head_yaw_camera.values; bc[i, j] = g.body_yaw_camera.values
hok &= np.isfinite(hc); bok &= np.isfinite(bc)
if "skel_tier" in st: hok &= (st["skel_tier"] >= 3)[..., None]; bok &= (st["skel_tier"] >= 3)[..., None]   # released store: same strong-link gate as the skeleton
rh = st["robot"][:, None, :, 2]
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
head, body = wrap(hc - np.pi / 2 + rh), wrap(bc - np.pi / 2 + rh)
pos = st["pos"][..., :2]; hd = st["pos"][..., 2]; disp = np.full(shp, np.nan, np.float32)
for r in range(20):
    a, b = max(0, r - 2), min(19, r + 2); disp[..., r] = np.linalg.norm(pos[..., b, :] - pos[..., a, :], axis=-1)
mv = np.isfinite(disp) & (disp >= 0.6) & st["person_valid"][..., None]
def share(ang):
    m = bok & mv & np.isfinite(ang) if ang is body else None
    return m
out = {"people": int(st["person_valid"].sum()), "people_without_alignment": int(miss), "rows_head_ok": int(hok.sum()), "rows_body_ok": int(bok.sum()), "rows_total": int(st["person_valid"].sum() * 20)}
for name, ang_cam, ok in (("body", bc, bok), ("head", hc, hok)):
    m = ok & mv
    for tag, ang in (("window_frame", wrap(ang_cam - np.pi / 2 + rh)), ("raw_camera_yaw", wrap(ang_cam))):
        d = np.abs(wrap(ang - hd))[m]; out[f"{name}_{tag}"] = {"n_moving_rows": int(m.sum()), "within45_of_heading": float((d < np.pi / 4).mean()), "within45_of_opposite": float((d > 3 * np.pi / 4).mean()), "median_abs_diff_deg": float(np.degrees(np.median(d)))}
np.savez_compressed(B / SD / ONAME, head=head.astype(np.float32), body=body.astype(np.float32), head_ok=hok, body_ok=bok, head_cam=hc, body_cam=bc)
(WS / "scand-hst/reports" / JNAME).write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
