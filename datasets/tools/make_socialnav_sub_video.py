"""Combine all SocialNav-SUB clips into one video with per-human bboxes and action labels.

Usage (from repo root):
  uv run --with opencv-python-headless --with numpy --with imageio-ffmpeg datasets/tools/make_socialnav_sub_video.py --direction robot
  uv run --with opencv-python-headless --with numpy --with imageio-ffmpeg datasets/tools/make_socialnav_sub_video.py --direction person
  ... --only 101_Spot_1_155 --png-only

--direction robot: what the robot does relative to each person (q_robot_action_pN)
--direction person: what each person does relative to the robot (q_person_action_pN)
The output is re-encoded to H.264 (playable in browsers) when imageio-ffmpeg is available.
"""

import argparse
import collections
import glob
import json
import os
import subprocess
from pathlib import Path

import cv2

DATASETS = Path(__file__).resolve().parent.parent

ACTION_COLORS = {  # BGR
    "not considering": (170, 170, 170),
    "avoiding": (0, 140, 255),
    "following": (255, 120, 0),
    "yielding to": (0, 200, 0),
    "overtaking": (0, 0, 230),
}
UNLABELED_COLOR = (90, 90, 90)
DIRECTION_TITLES = {"robot": "robot -> person", "person": "person -> robot"}
HEADER_H = 40


def load_sample(root, name):
    with open(os.path.join(root, "prompts", name, f"{name}_localized_obj_coords.json")) as f:
        coords = json.load(f)
    with open(os.path.join(root, "human_labels", name, "common_answers.json")) as f:
        answers = json.load(f)
    frames = sorted(
        glob.glob(os.path.join(root, "front_view", name, "*.jpg")),
        key=lambda p: int(os.path.splitext(os.path.basename(p))[0]),
    )
    return coords, answers, frames


def person_label(answers, p_idx, direction):
    key = f"q_{direction}_action_p{int(p_idx)}"
    if key not in answers:
        return None, None, []
    probs = answers[f"{key}_probabilities"]
    return answers[key][0], probs[0], list(zip(answers[key], probs))


def draw_vote_bar(canvas, x1, y_top, width, votes):
    """Stacked bar above the label: one segment per answer, width proportional to vote share."""
    bar_h = 8
    x = x1
    for i, (cls, prob) in enumerate(votes):
        seg = width - (x - x1) if i == len(votes) - 1 else int(round(width * prob))
        cv2.rectangle(canvas, (x, y_top - bar_h), (x + seg, y_top), ACTION_COLORS.get(cls, (255, 255, 255)), -1)
        x += seg
    cv2.rectangle(canvas, (x1, y_top - bar_h), (x1 + width, y_top), (0, 0, 0), 1)


def draw_legend(img):
    x, y = 10, HEADER_H + 10
    for cls, color in ACTION_COLORS.items():
        cv2.rectangle(img, (x, y), (x + 16, y + 16), color, -1)
        cv2.putText(img, cls, (x + 24, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        y += 24


def render_frame(frame_path, t, name, clip_idx, n_clips, n_frames, coords, answers, counts, show_unlabeled,
                 show_votes=False, direction="robot"):
    img = cv2.imread(frame_path)
    h, w = img.shape[:2]
    canvas = cv2.copyMakeBorder(img, HEADER_H, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    tracks = coords["track_id_to_object_trajectory"]
    id_map = coords["tracking_id_to_annotated_label_id"]
    for tid, entries in tracks.items():
        entry = next((e for e in entries if e["timestep"] == t), None)
        if entry is None:
            continue
        x1, y1, x2, y2 = (int(v) for v in entry["bbox"])
        y1 += HEADER_H
        y2 += HEADER_H
        if tid in id_map:
            cls, prob, votes = person_label(answers, id_map[tid], direction)
        else:
            cls, prob, votes = None, None, []
        if cls is None:
            if not show_unlabeled:
                continue
            cv2.rectangle(canvas, (x1, y1), (x2, y2), UNLABELED_COLOR, 1)
            continue
        counts[cls] += 1
        color = ACTION_COLORS.get(cls, (255, 255, 255))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        text = f"P{int(id_map[tid])} {cls} ({prob:.0%})"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        ty = max(y1, HEADER_H + th + 6)
        cv2.rectangle(canvas, (x1, ty - th - 6), (x1 + tw + 6, ty), color, -1)
        cv2.putText(canvas, text, (x1 + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        if show_votes and votes:
            draw_vote_bar(canvas, x1, ty - th - 6, tw + 6, votes)
    header = f"{name}   clip {clip_idx}/{n_clips}   frame {t + 1}/{n_frames}"
    cv2.putText(canvas, header, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    title = DIRECTION_TITLES[direction]
    (tw, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    cv2.putText(canvas, title, (canvas.shape[1] - tw - 10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 215, 255), 2, cv2.LINE_AA)
    draw_legend(canvas)
    return canvas


def reencode_h264(path):
    try:
        import imageio_ffmpeg
    except ImportError:
        print("imageio-ffmpeg not installed; leaving mp4v output (may not play in browsers)")
        return
    tmp = path + ".tmp.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", path, "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", tmp], check=True)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(DATASETS / "socialnav_sub" / "data"))
    parser.add_argument("--out", default=str(DATASETS / "socialnav_sub_videos" / "socialnav_sub_annotated.mp4"))
    parser.add_argument("--direction", choices=["robot", "person"], default="robot")
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--pause", type=int, default=0, help="extra repeats of each clip's last frame")
    parser.add_argument("--only", default=None, help="render a single sample name")
    parser.add_argument("--png-only", action="store_true", help="with --only: save frame 0 as PNG next to --out and exit")
    parser.add_argument("--show-votes", action="store_true", help="stacked bar of the full human answer distribution")
    parser.add_argument("--hide-unlabeled", action="store_true", help="skip tracks without a human action label")
    args = parser.parse_args()

    with open(os.path.join(args.root, "sample_info.json")) as f:
        names = sorted(s["folderpath"] for s in json.load(f)["samples"])
    if args.only:
        names = [args.only]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    counts = collections.Counter()
    writer = None
    total = 0
    for ci, name in enumerate(names, 1):
        coords, answers, frames = load_sample(args.root, name)
        for t, fp in enumerate(frames):
            canvas = render_frame(fp, t, name, ci, len(names), len(frames), coords, answers,
                                  counts, not args.hide_unlabeled, args.show_votes, args.direction)
            if args.png_only:
                png = os.path.splitext(args.out)[0] + f"_{name}_t{t}.png"
                cv2.imwrite(png, canvas)
                print("wrote", png)
                if t == 0:
                    break
                continue
            if writer is None:
                h, w = canvas.shape[:2]
                writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
            repeats = 1 + (args.pause if t == len(frames) - 1 else 0)
            for _ in range(repeats):
                writer.write(canvas)
                total += 1
    if writer is not None:
        writer.release()
        reencode_h264(args.out)
        print(f"wrote {args.out}: {total} frames at {args.fps} fps")
    print("labeled boxes drawn per class:", dict(counts))


if __name__ == "__main__":
    main()
