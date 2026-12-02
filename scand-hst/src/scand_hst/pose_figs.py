"""Figure for the guide: the SAME four person-frames drawn by the seven skeleton models (ViTDet-H boxes). Rows: walking away (near), walking toward, crossing, far. Columns: models. Output reports/pose_compare_vitdet/skeleton_grid.jpg
Usage: python -m scand_hst.pose_figs"""
import io, contextlib
import cv2, numpy as np
from . import pose_compare as PC
from .pose_common import load_refs, frame_path, OUTD, MAP, REPORTS
from .pose_compare import MODELS, wrap

EDGES = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]
COL = {"blaze_lite": (120, 180, 255), "blaze_full": (80, 150, 255), "blaze_heavy": (40, 110, 240), "rtmw3d_x": (90, 200, 90), "yolo11x_pose": (200, 160, 40), "vitpose_plus_large": (200, 90, 200), "hmr2_0b": (60, 60, 230)}
NAME = {"blaze_lite": "BlazePose lite", "blaze_full": "BlazePose full", "blaze_heavy": "BlazePose heavy", "rtmw3d_x": "RTMW3D-x", "yolo11x_pose": "YOLO11x-pose", "vitpose_plus_large": "ViTPose+ large", "hmr2_0b": "HMR2.0b"}


def main():
    with contextlib.redirect_stdout(io.StringIO()): PC.main()
    A = PC.ARR; refs = load_refs(); M = PC.load(); N = len(refs); mv, rel, mov = A["mv"], A["rel"], A["moving"]; phi = wrap(mv - rel); H = np.array([r["y1"] - r["y0"] for r in refs]); ok = np.ones(N, bool)
    for m in MODELS: ok &= M[m]["valid"][:, PC.TORSO].all(1)
    ok &= np.array([r["box_src"] == "vitdet" for r in refs]); good = ok & (H > 260) & (H < 520)
    rng = np.random.default_rng(7); picks = []
    for lab, sel in (("walking away, near", mov & (np.abs(phi) < np.radians(35))), ("walking toward", mov & (np.abs(phi) > np.radians(145))), ("crossing", mov & (np.abs(phi) > np.radians(65)) & (np.abs(phi) < np.radians(115)))):
        ix = np.where(good & sel)[0]; picks.append((lab, int(rng.choice(ix))))
    far = np.where(ok & (H > 120) & (H < 190))[0]; picks.append(("far person", int(rng.choice(far))))
    tw, th = 150, 330; rows = []
    for lab, i in picks:
        r = refs[i]; im = cv2.imread(str(frame_path(r["clip"], r["step"]))); Hh, Ww = im.shape[:2]; w, h = r["x1"] - r["x0"], r["y1"] - r["y0"]; x0, y0, x1, y1 = [int(v) for v in (r["x0"] - .2 * w, r["y0"] - .1 * h, r["x1"] + .2 * w, r["y1"] + .1 * h)]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; sc = th / (y1 - y0); tiles = []
        for m in MODELS:
            canvas = np.full((int((y1 - y0)), int(x1 - x0), 3), 40, np.uint8); xs0, ys0 = max(0, x0), max(0, y0); xs1, ys1 = min(Ww, x1), min(Hh, y1); canvas[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0] = im[ys0:ys1, xs0:xs1]; t = cv2.resize(canvas, None, fx=sc, fy=sc)
            kp = (M[m]["kp"][i] - np.array([x0, y0])) * sc; v = M[m]["valid"][i]
            for a, b in EDGES:
                if v[a] and v[b]: cv2.line(t, tuple(int(q) for q in kp[a]), tuple(int(q) for q in kp[b]), COL[m], 2, cv2.LINE_AA)
            for j in range(17):
                if v[j]: cv2.circle(t, tuple(int(q) for q in kp[j]), 3, (255, 255, 255), -1, cv2.LINE_AA)
            t = cv2.resize(t, (tw, th)); tiles.append(t)
        strip = np.full((22, tw * len(MODELS), 3), 24, np.uint8); cv2.putText(strip, f"{lab}  ({r['clip']} p{r['person']} step {r['step']}, box {int(h)} px)", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA); rows += [strip, np.hstack(tiles)]
    head = np.full((34, tw * len(MODELS), 3), 24, np.uint8)
    for k, m in enumerate(MODELS): cv2.putText(head, NAME[m], (k * tw + 6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COL[m], 1, cv2.LINE_AA)
    g = np.vstack([head] + rows); cv2.imwrite(str(REPORTS / "pose_compare_vitdet/skeleton_grid.jpg"), g, [cv2.IMWRITE_JPEG_QUALITY, 85]); print(g.shape, picks)


if __name__ == "__main__": main()
