"""Video per cohort clip, HEURISTIC view only (no survey label): every tracked person (survey cohort people and the other tracked people) coloured by the
rule-v3 + veto label of the current window (orange = rule says avoid, blue = rule says not avoid), with the score of Hybrid + visual cues trained on rule-v3 + veto
(scores_v3.csv from timeline_v3_score.py; mean of encoder seeds 0-2). Top left camera boxes, top right bird's-eye view (filled dot = score >= threshold chosen on
the survey, 0.63), bottom score over time per person, each segment coloured by that window's rule-v3 + veto label. One frame per window (0.2569 s), real time.
Output reports/timeline/video/all_clips_v3label.mp4. Usage: python stage2/timeline/timeline_video_v3.py all | CLIP ... (venv scand-hst, PYTHONPATH=src)"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import subprocess, sys, json
from pathlib import Path
import cv2, numpy as np, pandas as pd
sys.path.insert(0, str(_SELF.parents[1])); sys.path.insert(0, str(_SELF.parents[2] / "src"))
from rosbags.highlevel import AnyReader
from scand_hst import match_core as mc
from scand_hst.bag_inventory import BAG_DIR, recording_number
from timeline_windows import sample
from timeline_video import text, D, B, R, AV, NA, WH, GR

THR = json.load(open(D / "stage2a/timeline_filled/v3_threshold.json"))["threshold_all399"]; BEVR = 14.0


def card(proc, clip, n):
    fr = np.full((720, 1280, 3), 24, np.uint8); text(fr, clip, (60, 330), 1.4, WH, 2)
    text(fr, f"{n} tracked people; colour = rule-v3 + veto label of the current window (orange avoid, blue not avoid)", (60, 380), 0.65, GR)
    text(fr, f"line / P = Hybrid + visual cues trained on rule-v3 + veto; filled dot = P >= {THR:.2f}", (60, 415), 0.65, GR)
    for _ in range(6): proc.stdin.write(fr.tobytes())


def render(clip, proc):
    s1 = pd.read_csv(D / "stage2a/timeline_filled/scores_v3.csv"); s1 = s1[s1["clip"] == clip]
    s2 = pd.read_csv(D / "stage2a/timeline_extra/scores_v3.csv"); s2 = s2[s2["clip"] == clip]
    obs = pd.read_parquet(D / "timeline/obs.parquet"); obs = obs[obs["clip"] == clip]; ox = pd.read_parquet(D / "timeline/obs_extra.parquet"); ox = ox[ox["clip"] == clip]
    lk = pd.read_csv(B / "v1_stage2b/stage2b/sns_box_link.csv"); lk = lk[lk["clip"] == clip].set_index("person").truth
    rec = int(clip.split("_")[0]); cam = pd.read_parquet(mc.BULK / f"rec{rec}/camera_people.parquet")
    # one table for everybody: key = ("s", person) survey-cohort people, ("x", person) others; camera track id and position track
    S = pd.concat([s1.assign(key=[("s", p) for p in s1.person]), s2.assign(key=[("x", p) for p in s2.person])], ignore_index=True)
    trk = {("s", p): (int(lk[p]) if p in lk.index and np.isfinite(lk[p]) else None) for p in s1.person.unique()}; trk.update({("x", p): p - 1000 for p in s2.person.unique()})
    pos = {("s", p): d.sort_values("t_ns") for p, d in obs.groupby("person")}; pos.update({("x", p): d.sort_values("t_ns") for p, d in ox.groupby("person")})
    ts = np.sort(S.t_end_ns.unique()); lo, hi = int(ts[0]), int(ts[-1]); imgs = {}; last = -1
    with AnyReader([next(p for p in BAG_DIR.glob("*.bag") if recording_number(p) == rec)]) as r:
        conns = [c for c in r.connections if c.topic == "/image_raw/compressed"]
        for c, t, raw in r.messages(connections=conns, start=lo - 100_000_000, stop=hi + 100_000_000):
            if t - last >= 120_000_000: imgs[int(t)] = bytes(r.deserialize(raw, c.msgtype).data); last = t
    it = np.array(sorted(imgs)); X0, X1, Y0, Y1 = 60, 1250, 395, 690
    TW = lambda t: int(X0 + (t - lo) / max(hi - lo, 1) * (X1 - X0)); TY = lambda v: int(Y1 - min(v, 1.0) * (Y1 - Y0))
    G = {k: d.sort_values("t_end_ns") for k, d in S.groupby("key")}
    for t in ts:
        t = int(t); fr = np.full((720, 1280, 3), 24, np.uint8); now = S[S.t_end_ns == t]
        img = cv2.imdecode(np.frombuffer(imgs[int(it[np.argmin(np.abs(it - t))])], np.uint8), 1); sc = 640 / img.shape[1]; cb = cv2.resize(img, (640, 360))
        bev = np.full((360, 640, 3), 30, np.uint8); cx, cy = 320, 335; SS = 300 / BEVR
        for rr in range(3, int(BEVR) + 1, 3): cv2.circle(bev, (cx, cy), int(rr * SS), (60, 60, 60), 1)
        cv2.circle(bev, (cx, cy), 6, WH, -1); cv2.arrowedLine(bev, (cx, cy), (cx, cy - 22), WH, 2, tipLength=0.4); x_, y_, a_ = mc.pose_at(rec, float(t))
        for _, q in now.iterrows():
            k = q.key; c = AV if q.v3 else NA; tag = f"P={q.p_avoid:.2f} {'AVOID' if q.v3 else 'not'}"
            if trk.get(k) is not None:
                tr = cam[cam.track == trk[k]]
                if len(tr):
                    j = int(np.argmin(np.abs(tr.t_ns.values - t)))
                    if abs(tr.t_ns.values[j] - t) <= 150_000_000:
                        o = tr.iloc[j]; cv2.rectangle(cb, (int(o.x0 * sc), int(o.y0 * sc)), (int(o.x1 * sc), int(o.y1 * sc)), c, 2); text(cb, tag, (int(o.x0 * sc), max(int(o.y0 * sc) - 4, 28)), 0.42, c)
            if k in pos:
                xy = sample(pos[k], np.array([t]))[0]
                if np.isfinite(xy[0]):
                    dx, dy = xy - [x_, y_]; fx, fy = np.cos(a_) * dx + np.sin(a_) * dy, -np.sin(a_) * dx + np.cos(a_) * dy; px_, py_ = int(cx - fy * SS), int(cy - fx * SS)
                    if 0 <= px_ < 640 and 0 <= py_ < 360: cv2.circle(bev, (px_, py_), 8, c, -1 if q.p_avoid >= THR else 2); text(bev, f"{q.p_avoid:.2f}", (px_ + 10, py_ + 4), 0.4, c)
        fr[0:360, 0:640] = cb; text(fr, "camera: box colour = rule-v3 + veto label now", (6, 17), 0.5)
        fr[0:360, 640:1280] = bev; text(fr, f"bird's-eye (robot at bottom, rings 3 m); filled = P >= {THR:.2f}", (646, 17), 0.5)
        cv2.line(fr, (X0, TY(THR)), (X1, TY(THR)), GR, 1, cv2.LINE_AA); text(fr, f"{THR:.2f} = threshold chosen on survey", (X0 + 4, TY(THR) - 4), 0.4, GR)
        for k, d in G.items():
            a, v, l = d.t_end_ns.values, d.p_avoid.values, d.v3.values
            for i in range(1, len(d)):
                if a[i] - a[i - 1] > 400_000_000: continue
                cv2.line(fr, (TW(a[i - 1]), TY(v[i - 1])), (TW(a[i]), TY(v[i])), AV if l[i] else NA, 2 if l[i] else 1, cv2.LINE_AA)
        cv2.line(fr, (TW(t), Y0), (TW(t), Y1), WH, 2); cv2.rectangle(fr, (X0, Y0), (X1, Y1), GR, 1)
        for v in (0, 0.25, 0.5, 0.75, 1.0): text(fr, f"{v:.2f}", (14, TY(v) + 4), 0.4, GR)
        text(fr, "P(avoid) of Hybrid + visual cues trained on rule-v3 + veto, every tracked person; line colour = rule-v3 + veto label (orange avoid, blue not)", (X0, 382), 0.48)
        text(fr, f"t = {(t - lo) / 1e9:.1f} s   {clip}", (X0, 714), 0.5); proc.stdin.write(fr.tobytes())
    print(clip, len(ts), "frames", flush=True)


if __name__ == "__main__":
    import imageio_ffmpeg
    pp = pd.read_csv(D / "timeline/people.csv"); cl = sorted(pp["clip"].unique()) if sys.argv[1] == "all" else sys.argv[1:]
    out = R / ("all_clips_v3label.mp4" if sys.argv[1] == "all" else "test_v3label.mp4")
    proc = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1280x720", "-r", "3.9", "-i", "-", "-vf", "scale=1120:630,format=yuv420p", "-c:v", "libx264", "-crf", "34", "-preset", "medium", str(out)], stdin=subprocess.PIPE)
    s1 = pd.read_csv(D / "stage2a/timeline_filled/scores_v3.csv"); s2 = pd.read_csv(D / "stage2a/timeline_extra/scores_v3.csv")
    for c in cl:
        card(proc, c, s1[s1["clip"] == c].person.nunique() + s2[s2["clip"] == c].person.nunique()); render(c, proc)
    proc.stdin.close(); proc.wait()
