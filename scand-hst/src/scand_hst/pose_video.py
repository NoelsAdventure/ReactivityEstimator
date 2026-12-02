"""Video: seven skeleton models on the same person across consecutive SNS steps (ViTDet-H boxes). Four people: walking away, walking toward, crossing, far. Each frame = one step; rows are models as columns, like pose_figs.py.
Output reports/dataset_compare/skeletons.mp4.  Usage: POSE_BOXES=vitdet python -m scand_hst.pose_video"""
import io, contextlib, shutil, subprocess
import cv2, numpy as np
from . import pose_compare as PC
from .pose_common import load_refs, frame_path, REPORTS
from .pose_compare import MODELS, wrap
from .pose_figs import EDGES, COL, NAME

OUT = REPORTS / "dataset_compare"; FR = OUT / "frames_skeletons"


def main():
    with contextlib.redirect_stdout(io.StringIO()): PC.main()
    A = PC.ARR; refs = load_refs(); M = PC.load(); N = len(refs); mv, rel, mov = A["mv"], A["rel"], A["moving"]; phi = wrap(mv - rel); H = np.array([r["y1"] - r["y0"] for r in refs]); ok = np.array([r["box_src"] == "vitdet" for r in refs])
    for m in MODELS: ok &= M[m]["valid"][:, PC.TORSO].all(1)
    cats = {"walking away": mov & (np.abs(phi) < np.radians(35)), "walking toward": mov & (np.abs(phi) > np.radians(145)), "crossing": mov & (np.abs(phi) > np.radians(55)) & (np.abs(phi) < np.radians(125)), "far person": (H > 110) & (H < 200)}
    tracks = {}
    for i, r in enumerate(refs): tracks.setdefault((r["clip"], r["tid"]), []).append(i)
    picks = []
    for lab, sel in cats.items():
        best = None
        for k, ix in tracks.items():
            good = [i for i in ix if ok[i] and sel[i] and 200 < H[i] < 560 or (lab == "far person" and ok[i] and sel[i])]
            if len(good) >= 5 and (best is None or len(good) > len(best[1])): best = (k, sorted(good, key=lambda i: refs[i]["step"]))
        picks.append((lab, best))
    shutil.rmtree(FR, ignore_errors=True); FR.mkdir(parents=True); paths = []; tw, th = 150, 330
    for lab, (k, idx) in picks:
        for i in idx:
            r = refs[i]; im = cv2.imread(str(frame_path(r["clip"], r["step"]))); Hh, Ww = im.shape[:2]; w, h = r["x1"] - r["x0"], r["y1"] - r["y0"]; x0, y0, x1, y1 = [int(v) for v in (r["x0"] - .2 * w, r["y0"] - .1 * h, r["x1"] + .2 * w, r["y1"] + .1 * h)]; sc = th / (y1 - y0); tiles = []
            for m in MODELS:
                canvas = np.full((y1 - y0, x1 - x0, 3), 40, np.uint8); xs0, ys0, xs1, ys1 = max(0, x0), max(0, y0), min(Ww, x1), min(Hh, y1); canvas[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0] = im[ys0:ys1, xs0:xs1]; t = cv2.resize(canvas, None, fx=sc, fy=sc); kp = (M[m]["kp"][i] - np.array([x0, y0])) * sc; v = M[m]["valid"][i]
                for a, b in EDGES:
                    if v[a] and v[b]: cv2.line(t, tuple(int(q) for q in kp[a]), tuple(int(q) for q in kp[b]), COL[m], 2, cv2.LINE_AA)
                for j in range(17):
                    if v[j]: cv2.circle(t, tuple(int(q) for q in kp[j]), 3, (255, 255, 255), -1, cv2.LINE_AA)
                tiles.append(cv2.resize(t, (tw, th)))
            head = np.full((34, tw * 7, 3), 24, np.uint8)
            for q, m in enumerate(MODELS): cv2.putText(head, NAME[m], (q * tw + 6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COL[m], 1, cv2.LINE_AA)
            strip = np.full((24, tw * 7, 3), 24, np.uint8); cv2.putText(strip, f"{lab}   {r['clip']} p{r['person']}   step {r['step'] + 1}/10   box {int(h)} px", (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
            p = FR / f"{r['clip']}_{r['tid']}_{r['step']}.png"; cv2.imwrite(str(p), np.vstack([head, strip, np.hstack(tiles)])); paths.append(p)
    lst = FR / "list.txt"; lst.write_text("".join(f"file '{p}'\nduration 0.8\n" for p in paths)); import imageio_ffmpeg
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-vf", "fps=12,scale=1050:-2,format=yuv420p", "-c:v", "libx264", "-crf", "27", "-preset", "slow", str(OUT / "skeletons.mp4")], check=True); print([(l, b[0], len(b[1])) for l, b in picks], len(paths))


if __name__ == "__main__": main()
