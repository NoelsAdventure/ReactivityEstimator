"""Video: SNS stored boxes vs PHALP ViTDet-H vs our YOLO12m on the same SCAND bag frames (matched to the SNS JPEGs by pixels, bagframes/).
white = stored SNS box of a surveyed person; green = best-overlapping ViTDet-H box (score > 0.8); magenta = best-overlapping YOLO12m box (conf >= 0.25); label = IoU with the SNS box (green: ViTDet, magenta: YOLO).
Clips: 3 where YOLO agrees least with SNS relative to ViTDet, 2 where ViTDet agrees least, 3 typical. Each clip shows its 10 steps, all surveyed people in the clip.
Usage: python -m scand_hst.sns_det_video -> reports/sns_det_compare.mp4"""
import subprocess, shutil
import cv2, numpy as np, pandas as pd
from .sns_det_refs import OUT
from .sns_det_score import iou_mat

W_, G_, M_ = (255, 255, 255), (60, 220, 90), (220, 60, 220); FR = OUT / "frames_video"


def best(ref, P):
    if len(P) == 0: return None, 0.0
    m = iou_mat(ref[None], P[:, :4])[0]; j = int(np.argmax(m)); return P[j], float(m[j])


def box(im, b, col, th): cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, th)


def main():
    refs = pd.read_csv(OUT / "refs.csv"); P = {}
    for m, thr in (("vitdet", 0.8), ("yolo", 0.25)):
        d = pd.read_csv(OUT / f"pred_{m}_bag.csv"); d = d[d.score > thr] if m == "vitdet" else d[d.score >= thr]; P[m] = {k: g[["x0", "y0", "x1", "y1"]].values for k, g in d.groupby(["clip", "step"])}
    iv, iy = [], []
    for r in refs.itertuples():
        ref = np.array([r.x0, r.y0, r.x1, r.y1], float); iv.append(best(ref, P["vitdet"].get((r.clip, r.step), np.zeros((0, 4))))[1]); iy.append(best(ref, P["yolo"].get((r.clip, r.step), np.zeros((0, 4))))[1])
    refs["iv"], refs["iy"] = iv, iy; g = refs.groupby("clip").agg(v=("iv", "mean"), y=("iy", "mean"), n=("iv", "size")); g["gap"] = g.v - g.y
    rng = np.random.default_rng(0); gaps = list(g.sort_values("gap", ascending=False).index[:3]); bad_v = [c for c in g.sort_values("v").index if c not in gaps][:2]
    typ = [c for c in g.index[np.argsort(np.abs(g.gap - g.gap.median()))] if c not in gaps + bad_v][:3]
    sel = [("YOLO differs most", c) for c in gaps] + [("ViTDet differs most", c) for c in bad_v] + [("typical", c) for c in typ]
    shutil.rmtree(FR, ignore_errors=True); FR.mkdir(parents=True); paths = []
    for tag, c in sel:
        for s in range(10):
            im = cv2.imread(str(OUT / "bagframes" / c / f"{s}.jpg")); rr = refs[(refs["clip"] == c) & (refs.step == s)]
            for r in rr.itertuples():
                ref = np.array([r.x0, r.y0, r.x1, r.y1], float); bv, ivv = best(ref, P["vitdet"].get((c, s), np.zeros((0, 4)))); by, iyy = best(ref, P["yolo"].get((c, s), np.zeros((0, 4))))
                box(im, ref, W_, 5)
                if bv is not None and ivv > 0.1: box(im, bv, G_, 3)
                if by is not None and iyy > 0.1: box(im, by, M_, 2)
                cv2.putText(im, f"p{r.person} V{ivv:.2f} Y{iyy:.2f}", (int(r.x0), max(18, int(r.y0) - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4); cv2.putText(im, f"p{r.person} V{ivv:.2f} Y{iyy:.2f}", (int(r.x0), max(18, int(r.y0) - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            bar = np.zeros((90, im.shape[1], 3), np.uint8); st = g.loc[c]
            for i, (t, col) in enumerate([(f"{c}  step {s + 1}/10   [{tag}]   clip mean IoU: ViTDet {st.v:.2f}  YOLO {st.y:.2f}", (255, 255, 255)), ("white = SNS stored box   green = ViTDet-H (V = IoU)   magenta = YOLO12m (Y = IoU)", (200, 200, 200))]):
                cv2.putText(bar, t, (12, 32 + 36 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
            p = FR / f"{c}_{s}.png"; cv2.imwrite(str(p), np.vstack([bar, im])); paths.append(p)
    import imageio_ffmpeg
    lst = FR / "list.txt"; lst.write_text("".join(f"file '{p}'\nduration 0.8\n" for p in paths)); out = OUT.parent / "sns_det_compare.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-vf", "fps=15,scale=1280:-2,format=yuv420p", "-c:v", "libx264", str(out)], check=True)
    print("wrote", out, len(sel), "clips", [c for _, c in sel]); print(g.loc[[c for _, c in sel]].round(3).to_string())


if __name__ == "__main__": main()
