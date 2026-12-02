"""Video per cohort clip: the estimator's P(avoid) for each person from first detection to last, with the human label.
Top left camera frame (our track box per person: orange = human label avoid, blue = not avoid, label text = person, P(avoid), vote share); top right bird's-eye view in the robot frame at that moment (same colours, fill = P(avoid));
bottom P(avoid) of every person over time with the cursor, the labelled clip shaded (LABELLED CLIP flag while inside it; outside it the label is only an assumption), dashed lines at 0.5 and at the probe's training base rate 0.17.
One frame per scoring window (0.2569 s), played at real time. Output reports/timeline/video/<clip>.mp4. Usage: python stage2/timeline_video.py CLIP [CLIP ...] | all (venv scand-hst, PYTHONPATH=src)"""
import subprocess, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rosbags.highlevel import AnyReader
from scand_hst import match_core as mc
from scand_hst.bag_inventory import BAG_DIR, recording_number
from common import WS
from timeline_windows import sample

B = WS / "datasets/scand_stars_aligned"; D = B / "v1_stage2"; R = WS / "scand-hst/reports/timeline/video"; R.mkdir(exist_ok=True, parents=True)
AV, NA, WH, GR = (0, 94, 213), (178, 114, 0), (255, 255, 255), (150, 150, 150)   # BGR of #d55e00 / #0072b2
YMAX = 1.0; BEVR = 14.0
import os, json; SUF = {"stars": "_stars", "v3": "_v3"}.get(os.environ.get("TL_MODEL"), ""); V3 = SUF == "_v3"
THR = json.load(open(D / "stage2a/timeline_filled/v3_threshold.json"))["threshold_all399"] if V3 else 0.3; RANK = os.environ.get("TL_RANK") == "1"   # per-clip percentile of the score (a rank, not a probability)
def clip_rank(s, sx):
    v = np.concatenate([s.p_avoid.values, sx.p_avoid.values]); srt = np.sort(v)
    f = lambda a: (np.searchsorted(srt, a, side="right") - 0.5) / len(srt)
    s = s.copy(); sx = sx.copy(); s["p_avoid"] = f(s.p_avoid.values); sx["p_avoid"] = f(sx.p_avoid.values); return s, sx


def text(im, s, xy, sc=0.5, c=WH, th=1):
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)): cv2.putText(im, s, (xy[0] + dx, xy[1] + dy), 0, sc, (0, 0, 0), th, cv2.LINE_AA)
    cv2.putText(im, s, xy, 0, sc, c, th, cv2.LINE_AA)


GREY = (150, 150, 150); DARK = (90, 90, 90)


def card(proc, clip, n_avoid, n_other):
    fr = np.full((720, 1280, 3), 24, np.uint8); text(fr, clip, (60, 330), 1.4, WH, 2); text(fr, f"{n_avoid} human-labelled avoid people in this clip; grey = people with no human label", (60, 380), 0.7, GR, 1); text(fr, f"{n_other} unlabelled people tracked", (60, 415), 0.7, GR, 1)
    for _ in range(6): proc.stdin.write(fr.tobytes())


def render(clip, proc):
    s = pd.read_csv(D / ("stage2a/timeline_filled/scores" + SUF + ".csv")); s = s[s["clip"] == clip]; sx_ = pd.read_csv(D / ("stage2a/timeline_extra/scores" + SUF + ".csv")); sx_ = sx_[sx_["clip"] == clip]; 
    if RANK: s, sx_ = clip_rank(s, sx_)
    ox_ = pd.read_parquet(D / "timeline/obs_extra.parquet"); ox_ = ox_[ox_["clip"] == clip]; xtr = {p: d.sort_values("t_ns") for p, d in ox_.groupby("person")}; pp = pd.read_csv(D / "timeline/people.csv"); pp = pp[pp["clip"] == clip].set_index("person"); obs = pd.read_parquet(D / "timeline/obs.parquet"); obs = obs[obs["clip"] == clip]
    lk = pd.read_csv(B / "v1_stage2b/stage2b/sns_box_link.csv"); lk = lk[lk["clip"] == clip].set_index("person").truth; rec = int(clip.split("_")[0]); cam = pd.read_parquet(mc.BULK / f"rec{rec}/camera_people.parquet")
    ts = np.sort(s.t_end_ns.unique()); lo, hi = int(ts[0]), int(ts[-1]); c0, c1 = int(pp.clip_t0.iloc[0]), int(pp.clip_t1.iloc[0]); imgs = {}; last = -1
    with AnyReader([next(p for p in BAG_DIR.glob("*.bag") if recording_number(p) == rec)]) as r:
        conns = [c for c in r.connections if c.topic == "/image_raw/compressed"]
        for c, t, raw in r.messages(connections=conns, start=lo - 100_000_000, stop=hi + 100_000_000):
            if t - last >= 120_000_000: imgs[int(t)] = bytes(r.deserialize(raw, c.msgtype).data); last = t
    it = np.array(sorted(imgs)); people = sorted(pp.index, key=lambda p: (pp.person_action_label[p] != 0, -pp.pa0[p])); avoid = lambda p: pp.person_action_label[p] == 0
    tracks = {p: obs[obs.person == p].sort_values("t_ns") for p in people}; ff = [str(Path(__file__).resolve().parents[2] / "../x")]
    X0, X1, Y0, Y1 = 60, 1250, 395, 690; TW = lambda t: X0 + (t - lo) / max(hi - lo, 1) * (X1 - X0); TY = lambda v: int(Y1 - min(v, YMAX) / YMAX * (Y1 - Y0))
    for t in ts:
        t = int(t); fr = np.full((720, 1280, 3), 24, np.uint8); now = s[s.t_end_ns == t].set_index("person"); j = int(np.argmin(np.abs(it - t))); img = cv2.imdecode(np.frombuffer(imgs[int(it[j])], np.uint8), 1); sc = 640 / img.shape[1]
        cb = cv2.resize(img, (640, 360)); nx = sx_[sx_.t_end_ns == t].set_index("person")
        for p in nx.index:
            tr = cam[cam.track == p - 1000]; k = int(np.argmin(np.abs(tr.t_ns.values - t)))
            if abs(tr.t_ns.values[k] - t) > 150_000_000: continue
            o = tr.iloc[k]; cv2.rectangle(cb, (int(o.x0 * sc), int(o.y0 * sc)), (int(o.x1 * sc), int(o.y1 * sc)), GREY, 1); text(cb, f"{nx.p_avoid[p]:.2f}", (int(o.x0 * sc), max(int(o.y0 * sc) - 4, 28)), 0.4, GREY, 1)
        for p in now.index:
            if p not in lk.index or not np.isfinite(lk[p]): continue
            tr = cam[cam.track == int(lk[p])]; k = int(np.argmin(np.abs(tr.t_ns.values - t)))
            if abs(tr.t_ns.values[k] - t) > 150_000_000: continue
            o = tr.iloc[k]; c = AV if avoid(p) else NA; cv2.rectangle(cb, (int(o.x0 * sc), int(o.y0 * sc)), (int(o.x1 * sc), int(o.y1 * sc)), c, 2); text(cb, f"p{p} P={now.p_avoid[p]:.2f}" + ((" v3:AVOID" if now.v3[p] else " v3:no") if V3 else ""), (int(o.x0 * sc), max(int(o.y0 * sc) - 4, 28)), 0.5, c, 1)
        fr[0:360, 0:640] = cb; text(fr, "camera: our track box per person", (6, 17), 0.5)
        bev = np.full((360, 640, 3), 30, np.uint8); cx, cy = 320, 335; S = 300 / BEVR
        for rr in range(3, int(BEVR) + 1, 3): cv2.circle(bev, (cx, cy), int(rr * S), (60, 60, 60), 1)
        cv2.circle(bev, (cx, cy), 6, WH, -1); cv2.arrowedLine(bev, (cx, cy), (cx, cy - 22), WH, 2, tipLength=0.4); x_, y_, a_ = mc.pose_at(rec, float(t))
        for p in nx.index:
            xy = sample(xtr[p], np.array([t]))[0]
            if not np.isfinite(xy[0]): continue
            dx, dy = xy - [x_, y_]; fx, fy = np.cos(a_) * dx + np.sin(a_) * dy, -np.sin(a_) * dx + np.cos(a_) * dy; px_, py_ = int(cx - fy * S), int(cy - fx * S)
            if 0 <= px_ < 640 and 0 <= py_ < 360: cv2.circle(bev, (px_, py_), 6, GREY, -1 if nx.p_avoid[p] > THR else 1); text(bev, f"{nx.p_avoid[p]:.2f}", (px_ + 8, py_ + 3), 0.35, GREY)
        for p in now.index:
            xy = sample(tracks[p], np.array([t]))[0]
            if not np.isfinite(xy[0]): continue
            dx, dy = xy - [x_, y_]; fx, fy = np.cos(a_) * dx + np.sin(a_) * dy, -np.sin(a_) * dx + np.cos(a_) * dy; px_, py_ = int(cx - fy * S), int(cy - fx * S)
            if not (0 <= px_ < 640 and 0 <= py_ < 360): continue
            c = AV if avoid(p) else NA; v = now.p_avoid[p]; cv2.circle(bev, (px_, py_), 9, c, -1 if v > THR else 2); cv2.circle(bev, (px_, py_), 11, WH if c0 <= t <= c1 else (90, 90, 90), 1); text(bev, f"p{p} {v:.2f}" + (" v3:AV" if V3 and now.v3[p] else ""), (px_ + 12, py_ + 4), 0.45, c)
        fr[0:360, 640:1280] = bev; text(fr, "bird's-eye (robot at bottom, rings every 3 m); filled = P(avoid) > " + f"{THR:.2f}", (646, 17), 0.5)
        cv2.rectangle(fr, (int(TW(max(c0, lo))), Y0), (int(TW(min(c1, hi))), Y1), (55, 55, 55), -1)
        for v, nm in (((0.5, "0.5 = clip median"),) if RANK else (((THR, f"{THR:.2f} = threshold chosen on survey"),) if V3 else ((0.5, "0.5"), (0.17, "0.17 = base rate in probe training")))):
            cv2.line(fr, (X0, TY(v)), (X1, TY(v)), GR, 1, cv2.LINE_AA); text(fr, nm, (X0 + 4, TY(v) - 4), 0.4, GR)
        for p, d in sx_.groupby("person"):
            if len(d) < 2: continue
            d = d.sort_values("t_end_ns"); cv2.polylines(fr, [np.array([[TW(a), TY(b)] for a, b in zip(d.t_end_ns, d.p_avoid)], np.int32)], False, DARK, 1, cv2.LINE_AA)
        for p in people:
            d = s[s.person == p].sort_values("t_end_ns")
            if len(d) < 2: continue
            c = AV if avoid(p) else NA; pts = np.array([[TW(a), TY(b)] for a, b in zip(d.t_end_ns, d.p_avoid)], np.int32); cv2.polylines(fr, [pts], False, c, 2 if avoid(p) else 1, cv2.LINE_AA)
            vs = TY(pp.pa0[p]) if avoid(p) else None
            if vs is not None: cv2.line(fr, (int(TW(max(c0, lo))), vs), (int(TW(min(c1, hi))), vs), WH, 1)
        if V3:   # rule-v3 + veto label strips (one row per labelled person, top of the panel): thick = rule says avoid in that window
            for k_, p in enumerate(people):
                d = s[s.person == p].sort_values("t_end_ns"); yy = Y0 + 6 + 5 * k_; c = AV if avoid(p) else NA
                cv2.line(fr, (X0, yy), (X1, yy), (45, 45, 45), 1)
                for a, v3_ in zip(d.t_end_ns, d.v3):
                    if v3_: cv2.line(fr, (int(TW(a - 128_000_000)), yy), (int(TW(a + 128_000_000)), yy), c, 4)
                text(fr, f"p{p}", (X1 + 4, yy + 4), 0.32, c)
        cv2.line(fr, (int(TW(t)), Y0), (int(TW(t)), Y1), WH, 2); cv2.rectangle(fr, (X0, Y0), (X1, Y1), GR, 1)
        for v in (0, 0.25, 0.5, 0.75, 1.0): text(fr, f"{v:.1f}", (22, TY(v) + 4), 0.4, GR)
        text(fr, ("within-clip rank of P(avoid) (0 lowest, 1 highest in this clip)" if RANK else ("P(avoid) Hybrid+cues trained on rule-v3+veto | top strips = rule-v3+veto avoid" if V3 else "estimator P(avoid)"))+"   orange = human-labelled avoid people, blue = not avoid   white tick = annotator avoid vote share   grey = unlabelled people", (X0, 382), 0.5)
        inside = c0 <= t <= c1; text(fr, "LABELLED CLIP (human label applies)" if inside else "outside the labelled clip: label is only an assumption", (X0, 714), 0.55, (0, 220, 0) if inside else (0, 180, 255), 1)
        text(fr, f"t = {(t - lo) / 1e9:.1f} s   {clip}", (1000, 714), 0.5); proc.stdin.write(fr.tobytes())
    print(clip, len(ts), "frames", flush=True)


if __name__ == "__main__":
    import imageio_ffmpeg
    pp = pd.read_csv(D / "timeline/people.csv"); xx = pd.read_csv(D / ("stage2a/timeline_extra/scores" + SUF + ".csv")); cl = sorted(pp["clip"].unique()) if sys.argv[1] == "all" else sys.argv[1:]
    proc = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1280x720", "-r", "3.9", "-i", "-", "-vf", "scale=1120:630,format=yuv420p", "-c:v", "libx264", "-crf", "34", "-preset", "medium", str(R / (("all_clips_rank.mp4" if RANK else "all_clips" + SUF + ".mp4") if sys.argv[1] == "all" else "test.mp4"))], stdin=subprocess.PIPE)
    for c in cl:
        g = pp[pp["clip"] == c]; card(proc, c, int((g.person_action_label == 0).sum()), xx[xx["clip"] == c].person.nunique()); render(c, proc)
    proc.stdin.close(); proc.wait()
