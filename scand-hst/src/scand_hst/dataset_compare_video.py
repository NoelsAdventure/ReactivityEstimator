"""Video: where each source puts the same SNS people. Left: bag frame with the SNS boxes (p<id>). Right: bird's-eye view in the clip's step-0 robot frame (x forward = up, y left = left), robot as a triangle with its trail.
white circle = released SNS position, green square = foot point on the SNS box, red diamond = HMR2.0b on the SNS box, cyan triangle = VoxelNeXt detection paired to the box, magenta cross = CODa-16 detection paired to the box. Faint lines = the person's earlier steps.
Clips are chosen for variety (crowded, far people, near people), not at random. Output reports/dataset_compare/positions.mp4.  Usage: python -m scand_hst.dataset_compare_video"""
import subprocess, shutil
import cv2, numpy as np, pandas as pd
from .sns_det_refs import OUT as DET

REP = DET.parent; OUT = REP / "dataset_compare"; FR = OUT / "frames_positions"; S = 36.0   # px per metre in the BEV
W_, G_, R_, C_, M_ = (255, 255, 255), (80, 210, 90), (70, 70, 235), (255, 210, 60), (230, 70, 230)


def pick(df):
    st = df.groupby("clip").agg(n=("person", "nunique"), rng=("sns_x", lambda s: float(np.nanmedian(np.abs(s)))), has=("vox_x", lambda s: s.notna().mean()), mid=("hmr2_x", lambda s: s.notna().mean()))
    st = st[(st.has > 0.6)]; out = []
    for lab, key in (("crowded", st.n.sort_values(ascending=False)), ("far people", st.rng.sort_values(ascending=False)), ("near people", st.rng.sort_values())):
        for c in key.index:
            if c not in [o[1] for o in out]: out.append((lab, c)); 
            if sum(1 for o in out if o[0] == lab) >= 2: break
    return out


def bev(df_c, step, size=(640, 640)):
    im = np.full((size[1], size[0], 3), 22, np.uint8); cx, cy = size[0] // 2, size[1] - 90; P = lambda x, y: (int(cx - y * S), int(cy - x * S))
    for r in (2, 4, 6, 8, 10, 12, 14): cv2.circle(im, (cx, cy), int(r * S), (48, 52, 60), 1, cv2.LINE_AA); cv2.putText(im, f"{r} m", (cx + 4, cy - int(r * S) - 3), 0, 0.4, (110, 118, 130), 1, cv2.LINE_AA)
    rob = df_c.groupby("step")[["rob_x", "rob_y", "rel_yaw"]].first().sort_index()
    for a, b in zip(list(rob.index)[:-1], list(rob.index)[1:]):
        if b <= step: cv2.line(im, P(rob.loc[a, "rob_x"], rob.loc[a, "rob_y"]), P(rob.loc[b, "rob_x"], rob.loc[b, "rob_y"]), (130, 130, 140), 1, cv2.LINE_AA)
    rx, ry, yaw = rob.loc[step]; p0 = P(rx, ry); tri = np.array([[0.5, 0], [-0.3, 0.25], [-0.3, -0.25]]); c_, s_ = np.cos(yaw), np.sin(yaw); pts = np.array([P(rx + c_ * a - s_ * b, ry + s_ * a + c_ * b) for a, b in tri], np.int32); cv2.fillPoly(im, [pts], (200, 200, 210))
    for tid, g in df_c.groupby("tid"):
        g = g.sort_values("step"); gs = g[g.step <= step]
        for col, (xk, yk) in ((W_, ("sns_x", "sns_y")), (G_, ("fp_x", "fp_y")), (R_, ("hmr2_x", "hmr2_y")), (C_, ("vox_x", "vox_y")), (M_, ("coda_x", "coda_y"))):
            pts_ = [(P(r[xk], r[yk]), r.step) for r in gs.itertuples() if np.isfinite(getattr(r, xk))] if False else [(P(getattr(r, xk), getattr(r, yk)), r.step) for r in gs.itertuples() if np.isfinite(getattr(r, xk))]
            for (a, sa), (b, sb) in zip(pts_[:-1], pts_[1:]): cv2.line(im, a, b, tuple(int(v * 0.45) for v in col), 1, cv2.LINE_AA)
        cur = g[g.step == step]
        if not len(cur): continue
        r = cur.iloc[0]
        def mk(xk, yk, col, shape):
            if not np.isfinite(r[xk]): return
            x, y = P(r[xk], r[yk])
            if shape == "o": cv2.circle(im, (x, y), 7, col, 2, cv2.LINE_AA); cv2.circle(im, (x, y), 2, col, -1, cv2.LINE_AA)
            elif shape == "s": cv2.rectangle(im, (x - 5, y - 5), (x + 5, y + 5), col, -1)
            elif shape == "d": cv2.polylines(im, [np.array([[x, y - 7], [x + 7, y], [x, y + 7], [x - 7, y]], np.int32)], True, col, 2, cv2.LINE_AA)
            elif shape == "t": cv2.polylines(im, [np.array([[x, y - 7], [x + 7, y + 6], [x - 7, y + 6]], np.int32)], True, col, 2, cv2.LINE_AA)
            else: cv2.line(im, (x - 6, y - 6), (x + 6, y + 6), col, 2, cv2.LINE_AA); cv2.line(im, (x - 6, y + 6), (x + 6, y - 6), col, 2, cv2.LINE_AA)
        for xk, yk, col, sh in (("vox_x", "vox_y", C_, "t"), ("coda_x", "coda_y", M_, "x"), ("fp_x", "fp_y", G_, "s"), ("hmr2_x", "hmr2_y", R_, "d"), ("sns_x", "sns_y", W_, "o")): mk(xk, yk, col, sh)
        x, y = P(r.sns_x, r.sns_y); cv2.putText(im, f"p{int(r.person)}", (x + 9, y - 9), 0, 0.5, W_, 1, cv2.LINE_AA)
    return im


def render(df, lab, clip):
    d = df[df["clip"] == clip]; paths = []; FR.mkdir(parents=True, exist_ok=True)
    for step in range(10):
        ds = d[d.step == step]
        if not len(ds): continue
        b = np.array(cv2.imread(str(DET / "bagframes" / clip / f"{step}.jpg"))); b = cv2.resize(b, (640, 360))
        for r in ds.itertuples(): cv2.rectangle(b, (int(r.x0 / 2), int(r.y0 / 2)), (int(r.x1 / 2), int(r.y1 / 2)), W_, 2); cv2.putText(b, f"p{int(r.person)}", (int(r.x0 / 2) + 3, int(r.y0 / 2) + 16), 0, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
        e = lambda a, bb: np.hypot(ds[a + "_x"] - ds[bb + "_x"], ds[a + "_y"] - ds[bb + "_y"]).median()
        txt = [f"median distance to the SNS position at this step (m):", f"  foot point {e('fp', 'sns'):.2f}   HMR2 {e('hmr2', 'sns'):.2f}", f"  VoxelNeXt {e('vox', 'sns'):.2f}   CODa-16 {e('coda', 'sns'):.2f}", f"people at this step: {len(ds)}   VoxelNeXt pairs {int(ds.vox_x.notna().sum())}, CODa pairs {int(ds.coda_x.notna().sum())}"]
        panel = np.full((280, 640, 3), 22, np.uint8)
        for i, t in enumerate(txt): cv2.putText(panel, t, (10, 28 + 26 * i), 0, 0.55, (225, 228, 235), 1, cv2.LINE_AA)
        for i, (col, nm) in enumerate(((W_, "o SNS (released)"), (G_, "[] foot point"), (R_, "<> HMR2.0b"), (C_, "^ VoxelNeXt"), (M_, "x CODa-16"))): cv2.putText(panel, nm, (10 + (i % 3) * 210, 150 + 28 * (i // 3)), 0, 0.55, col, 1, cv2.LINE_AA)
        cv2.putText(panel, "faint lines: earlier steps of the same person", (10, 225), 0, 0.45, (150, 158, 170), 1, cv2.LINE_AA)
        left = np.vstack([b, panel]); right = bev(d, step); head = np.full((34, 1280, 3), 12, np.uint8); cv2.putText(head, f"{clip}  [{lab}]  step {step + 1}/10", (10, 23), 0, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        p = FR / f"{clip}_{step}.png"; cv2.imwrite(str(p), np.vstack([head, np.hstack([left, right])])); paths.append(p)
    return paths


if __name__ == "__main__":
    shutil.rmtree(FR, ignore_errors=True); df = pd.read_csv(OUT / "positions_all.csv"); sel = pick(df); paths = []
    for lab, c in sel: paths += render(df, lab, c)
    lst = FR / "list.txt"; lst.write_text("".join(f"file '{p}'\nduration 1.0\n" for p in paths)); import imageio_ffmpeg
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-vf", "fps=12,scale=1280:-2,format=yuv420p", "-c:v", "libx264", "-crf", "29", "-preset", "slow", str(OUT / "positions.mp4")], check=True)
    print(sel, len(paths), "frames"); 
