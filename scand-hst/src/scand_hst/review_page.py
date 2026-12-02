"""Build the Stage 1 pilot review page (single self-contained HTML, numbers read from the report files).

Usage: python -m scand_hst.review_page   -> scand-hst/reports/stage1_review.html
Reviews entered on the published page are stored in the artifact `db` collection `reviews` (doc id = item id).
"""

import base64
import html
import json
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[3]
REP = WS / "scand-hst" / "reports"
OUT = WS / "datasets" / "scand_stars_aligned" / "v0_pilot"


def j(name):
    return json.loads((REP / name).read_text())


def img(name, alt):
    b = base64.b64encode((REP / name).read_bytes()).decode()
    return f'<img src="data:image/jpeg;base64,{b}" alt="{html.escape(alt)}" loading="lazy">'


def table(head, rows, cls=""):
    th = "".join(f"<th>{h}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="tbl"><table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def main():
    al = j("alignment_pilot.json")
    cal = j("camera_calibration.json")
    dl = j("depth_lift_eval.json")["results"]
    mt = j("matching_test_67_Spot_0_200_indoor.json")
    sp = j("split_audit.json")
    cov = j("sns_pose_coverage.json")
    A = json.loads((OUT / "association_67_Spot_0_200.json").read_text())
    import pandas as pd

    mm = pd.read_parquet(OUT.parent / "v1_match" / "person_matches.parquet")
    order = ["verified", "probable", "lidar_candidate", "ambiguous", "episode_ambiguous"]
    st = mm.groupby(["split", "status"]).size().unstack(fill_value=0).reindex(columns=order, fill_value=0)
    st.loc["all"] = st.sum()
    ms_tbl = table(["split", *[c.replace("_", " ") for c in order], "total"],
                   [[k, *[f"{int(v):,}" for v in r], f"{int(r.sum()):,}"] for k, r in st.iterrows()])
    cl = ["avoid", "follow", "overtake", "yield", "not_consider"]
    allc, verc, strc = (mm.groupby("label").size().reindex(cl, fill_value=0), mm[mm.status == "verified"].groupby("label").size().reindex(cl, fill_value=0),
                        mm[mm.strong.fillna(False).astype(bool)].groupby("label").size().reindex(cl, fill_value=0))
    ms_class = table(["released class", "people", "verified", "share verified", "strong"],
                     [[c, f"{allc[c]:,}", f"{verc[c]:,}", f"{100 * verc[c] / allc[c]:.0f}%", f"{strc[c]:,}"] for c in cl])

    # alignment table
    rows = []
    for name, a in sorted(al["stars"].items()):
        c = a["candidates"]
        rows.append([f"<code>{name}</code>", "pilot window" if name == "67_Spot_0_200" else "validation",
                     c[0]["start_odom_idx"], f"{c[0]['mean_resid_m']:.0e}",
                     f"{c[1]['start_odom_idx']} ({c[1]['mean_resid_m']:.3f} m)", f"{a['duration_s']:.2f} s"])
    align_tbl = table(["episode", "role", "start odom sample", "match residual (m)", "closest other start", "duration"], rows)
    sns = al["sns"]["101_Spot_1_155"]
    sns_ok = all(v["ok"] for v in sns["jpeg_verification"].values())
    sns_mse = max(v["best_mse"] for v in sns["jpeg_verification"].values())

    # per-person feature table
    prow = []
    for n in ("67_Spot_0_200", "101_Spot_1_155"):
        z = np.load(OUT / "features" / f"{n}.npz")
        for p, pid in enumerate(z["person_ids"]):
            prow.append([f"<code>{n}</code>", f"p{pid}", int(z["track_present"][p].sum()), int(z["pose_detected"][p].sum()),
                         int(z["head_ear_only_valid"][p].sum()), int(z["head_valid"][p].sum()), int(z["body_valid"][p].sum())])
    feat_tbl = table(["window", "person", "frames with a track", "pose found", "head: ears only", "head: ears + face", "body orientation"], prow)

    pp = A["persons"]

    def pcard(pid, extra):
        r = pp[pid]
        return (f'<dl class="kv"><dt>Status</dt><dd><span class="chip {"ok" if r["status"] == "candidate" else "warn"}">{r["status"]}</span></dd>'
                f'<dt>Released label</dt><dd>{r["label"]}</dd><dt>Matched track</dt><dd>{r["track"]}</dd>'
                f'<dt>Frames scored</dt><dd>{r["n_frames_scored"]} of {r["n_expected_visible"]} expected in view</dd>'
                f'<dt>Margin to next track</dt><dd>{r["margin_to_next_track"]:.2f} (cost units)</dd>'
                f'<dt>Best detection is another track</dt><dd>{r["n_frames_best_detection_is_other_track"]} frames</dd>'
                f'<dt>Position-only check</dt><dd>{extra}</dd></dl>')

    d78, d80 = mt["methods"]["depth"]["78"], mt["methods"]["depth"]["80"]
    g78, g80 = mt["methods"]["ground"]["78"], mt["methods"]["ground"]["80"]
    c78 = pcard("78", f"depth model picks track {d78['track']} (margin {d78['margin_m']:.2f} m); ground-plane model picks track {g78['track']} (margin {g78['margin_m']:.2f} m)")
    c80 = pcard("80", f"depth model picks track {d80['track']} (margin {d80['margin_m']:.2f} m); ground-plane model picks track {g80['track']} (margin {g80['margin_m']:.2f} m)")

    dl_tbl = table(["position source", "people", "median error (m)", "90th percentile (m)", "median range bias (m)"],
                   [[k.replace("_", " "), v["n"], f"{v['euclid_median_m']:.2f}", f"{v['euclid_p90_m']:.1f}", f"{v['x_median_signed_m']:+.2f}"]
                    for k, v in (("ground_plane_model", dl["ground_plane_model"]), ("depth, indoor model", dl["indoor"]), ("depth, outdoor model", dl["outdoor"]))])

    rel, grp = sp["release_split"], sp["grouped_split"]
    gaps = sorted(v["min_segment_gap"] for v in rel["per_recording"].values())
    cls = ["avoid", "follow", "overtake", "yield", "not_consider"]
    sup_rows = [[k.replace("_split:", " / "), *[sp["class_support"][k][c] for c in cls]] for k in
                ("release_split:train", "release_split:val", "grouped_split:train", "grouped_split:val")]
    sup_tbl = table(["split", *cls], sup_rows)

    items = [
        {"id": "assoc-67_Spot_0_200-p78", "q": "Is p78 the person in track 1 (black top, jeans, walking toward and past the robot)?",
         "opts": [["correct", "Yes, same person"], ["wrong", "No"], ["unsure", "Cannot tell"]]},
        {"id": "assoc-67_Spot_0_200-p80", "q": "Is p80 the person in track 3 (yellow top, in the queue at the left edge)?",
         "opts": [["correct", "Yes, same person"], ["wrong", "No"], ["unsure", "Cannot tell"]]},
        {"id": "match-review-video", "q": "In the verified clips of the matching video, is the green box the person the white dot follows?",
         "opts": [["yes", "Yes in all or nearly all"], ["some", "Wrong in some"], ["no", "Wrong in many"]]},
        {"id": "head-face-evidence", "q": "Do the face-evidence head cues look right on the head crops below?",
         "opts": [["good", "Looks right"], ["strict", "Too strict"], ["loose", "Too loose"]]},
        {"id": "decision-split", "q": "Which split should our results use first?",
         "opts": [["grouped", "Recording-grouped"], ["release", "Release split"], ["both", "Both, reported side by side"]]},
        {"id": "decision-next", "q": "Which route should the matching work take next?",
         "opts": [["smpl", "Register for SMPL, use 4D-Humans"], ["authors", "Email the authors first"], ["both", "Do both"]]},
    ]

    page = TEMPLATE
    repl = {
        "__ALIGN_TBL__": align_tbl, "__SNS_OK__": "all 10 released JPEGs match a bag frame uniquely" if sns_ok else "check failed",
        "__SNS_MSE__": f"{sns_mse:.2f}", "__SNS_FIRST__": str(sns["first_odom_idx"]),
        "__CAL_F__": f"{cal['params']['f']:.0f}", "__CAL_H__": f"{cal['params']['camera_height_m']:.2f}",
        "__CAL_U__": f"{cal['leave_one_recording_out']['u']['median']:.0f}", "__CAL_U90__": f"{cal['leave_one_recording_out']['u']['p90']:.0f}",
        "__CAL_V__": f"{cal['leave_one_recording_out']['v']['median']:.0f}",
        "__C78__": c78, "__C80__": c80, "__FEAT_TBL__": feat_tbl, "__DL_TBL__": dl_tbl,
        "__IMG_ASSOC__": img("review_assoc_67.jpg", "Six frames of the 67_Spot_0_200 window with detections, tracks and predicted positions"),
        "__IMG_SKEL67__": img("review_skel_67.jpg", "Skeleton overlay frames for the 67_Spot_0_200 window"),
        "__IMG_SKEL101__": img("review_skel_101.jpg", "Skeleton overlay frames for the 101_Spot_1_155 clip"),
        "__IMG_P3P4__": img("review_head_p3p4.jpg", "Head crops of two people across ten frames with face scores"),
        "__IMG_HEADS__": img("review_head_sample42.jpg", "Forty-two random head crops with face scores"),
        "__COV_N__": f"{cov['person_frames']:,}", "__COV_POSE__": f"{cov['pose_detected']:,}", "__COV_EAR__": f"{cov['head_ear_only_valid']:,}",
        "__COV_FACE__": f"{cov['head_valid_with_face_evidence']:,}", "__COV_BODY__": f"{cov['body_valid']:,}",
        "__COV_POSE_PCT__": f"{100 * cov['pose_detected'] / cov['person_frames']:.0f}",
        "__COV_FACE_PCT__": f"{100 * cov['head_valid_with_face_evidence'] / cov['person_frames']:.0f}",
        "__SHARED_N__": str(len(rel["recordings_shared_train_val"])), "__SHARED_EP__": str(rel["episodes_in_shared_recordings"]),
        "__SHARED_PCT__": f"{100 * rel['share_of_val_episodes_in_shared_recordings']:.0f}",
        "__GAP_MIN__": str(min(gaps)), "__GAP_MAX__": str(max(gaps)), "__GAP_ONE__": str(sum(1 for g in gaps if g == 1)),
        "__G_VAL_REC__": str(grp["n_val_recordings"]), "__G_TR__": f"{grp['n_train_episodes']:,}", "__G_VA__": f"{grp['n_val_episodes']:,}",
        "__SUP_TBL__": sup_tbl, "__MS_TBL__": ms_tbl, "__MS_CLASS__": ms_class, "__MS_N__": f"{len(mm):,}",
        "__MS_VER__": f"{int((mm.status == 'verified').sum()):,}", "__MS_STRONG__": f"{int(mm.strong.fillna(False).astype(bool).sum()):,}", "__ITEMS__": json.dumps(items),
    }
    for k, v in repl.items():
        page = page.replace(k, v)
    assert "__" not in page.replace("__proto__", ""), [t for t in page.split() if t.startswith("__")][:5]
    (REP / "stage1_review.html").write_text(page)
    print("wrote", REP / "stage1_review.html", f"{len(page) / 1e6:.2f} MB")


TEMPLATE = r"""<title>Stage 1 Pilot Review</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
/* Layout: one review column. Open decisions first, then the evidence in the order the pipeline runs. */
:root {
  --bg: #f6f7f9; --surface: #ffffff; --fg: #1d2530; --muted: #5a6675; --line: #dde2e9;
  --accent: #0e6f8c; --accent-fg: #ffffff; --ok: #1f7a4d; --ok-bg: #e2f3ea; --warn: #9a5b00; --warn-bg: #fbeed5; --bad: #a3322c; --bad-bg: #f8e1df;
  --sans: "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif; --mono: "IBM Plex Mono", ui-monospace, "SF Mono", Menlo, monospace;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #12161c; --surface: #1a2029; --fg: #e6eaf0; --muted: #9aa6b5; --line: #2c3541;
  --accent: #5fc0dc; --accent-fg: #0d1a20; --ok: #6fd3a0; --ok-bg: #173325; --warn: #f0b95e; --warn-bg: #3a2c12; --bad: #ef8f88; --bad-bg: #3b1b19; color-scheme: dark; } }
:root[data-theme="dark"] {
  --bg: #12161c; --surface: #1a2029; --fg: #e6eaf0; --muted: #9aa6b5; --line: #2c3541;
  --accent: #5fc0dc; --accent-fg: #0d1a20; --ok: #6fd3a0; --ok-bg: #173325; --warn: #f0b95e; --warn-bg: #3a2c12; --bad: #ef8f88; --bad-bg: #3b1b19; color-scheme: dark; }
body { background: var(--bg); color: var(--fg); font-family: var(--sans); font-size: 15px; line-height: 1.55;
  padding-block: 24px 64px; padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); }
main { max-width: 920px; margin: 0 auto; display: flex; flex-direction: column; gap: 36px; }
h1 { font-size: 28px; line-height: 1.2; margin: 0; font-weight: 600; text-wrap: balance; }
h2 { font-size: 19px; margin: 0 0 12px; font-weight: 600; text-wrap: balance; }
h3 { font-size: 15px; margin: 18px 0 6px; font-weight: 600; }
p { margin: 0 0 10px; max-width: 70ch; } code, .mono { font-family: var(--mono); font-size: 0.9em; }
.lede { color: var(--muted); max-width: 70ch; margin-top: 8px; }
section { display: flex; flex-direction: column; min-width: 0; }
.panel { background: var(--surface); border: 1px solid var(--line); border-radius: 6px; padding: 16px; min-width: 0; }
.tbl { overflow-x: auto; border: 1px solid var(--line); border-radius: 6px; background: var(--surface); }
table { border-collapse: collapse; width: 100%; font-size: 13.5px; } th, td { text-align: left; padding: 8px 12px; border-bottom: 1px solid var(--line); vertical-align: top; }
th { color: var(--muted); font-weight: 500; font-size: 12px; letter-spacing: 0.03em; text-transform: uppercase; white-space: nowrap; } tr:last-child td { border-bottom: 0; }
td { font-variant-numeric: tabular-nums; }
img { display: block; width: 100%; height: auto; border-radius: 4px; border: 1px solid var(--line); }
.caption { color: var(--muted); font-size: 13px; margin-top: 6px; max-width: 80ch; }
.chip { display: inline-block; padding: 1px 8px; border-radius: 10px; font-size: 12px; font-weight: 500; }
.chip.ok { background: var(--ok-bg); color: var(--ok); } .chip.warn { background: var(--warn-bg); color: var(--warn); } .chip.bad { background: var(--bad-bg); color: var(--bad); }
.grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px; }
dl.kv { display: grid; grid-template-columns: max-content 1fr; gap: 6px 14px; margin: 0; font-size: 14px; } dl.kv dt { color: var(--muted); } dl.kv dd { margin: 0; min-width: 0; }
.review { display: flex; flex-direction: column; gap: 8px; padding: 14px 16px; border: 1px solid var(--line); border-radius: 6px; background: var(--surface); }
.review .q { font-weight: 500; } .review .row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.review button { font: inherit; font-size: 14px; padding: 6px 12px; border-radius: 5px; border: 1px solid var(--line); background: var(--bg); color: var(--fg); cursor: pointer; }
.review button:hover { border-color: var(--accent); } .review button:focus-visible, .review textarea:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.review button[aria-pressed="true"] { background: var(--accent); color: var(--accent-fg); border-color: var(--accent); }
.review textarea { font: inherit; font-size: 14px; width: 100%; min-height: 44px; padding: 8px; border-radius: 5px; border: 1px solid var(--line); background: var(--bg); color: var(--fg); resize: vertical; }
.review .state { color: var(--muted); font-size: 12.5px; }
.facts { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; }
.fact { border-left: 3px solid var(--accent); padding: 2px 0 2px 12px; } .fact b { display: block; font-size: 22px; font-weight: 600; font-variant-numeric: tabular-nums; } .fact span { color: var(--muted); font-size: 13px; }
ul.plain { margin: 0; padding-left: 20px; max-width: 75ch; } ul.plain li { margin-bottom: 6px; }
video { display: block; width: 100%; height: auto; border-radius: 4px; border: 1px solid var(--line); background: #000; }
ol.pipe { list-style: none; counter-reset: step; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 8px; }
ol.pipe li { counter-increment: step; display: grid; grid-template-columns: 28px 1fr; gap: 10px; padding: 10px 12px; border: 1px solid var(--line); border-radius: 6px; background: var(--surface); min-width: 0; }
ol.pipe li::before { content: counter(step); width: 24px; height: 24px; border-radius: 50%; background: var(--accent); color: var(--accent-fg); font-size: 13px; font-weight: 600; display: grid; place-items: center; }
ol.pipe li b { display: block; font-weight: 600; } ol.pipe li span { color: var(--muted); font-size: 14px; }
.sub { margin-top: 20px; }
@media (max-width: 520px) { h1 { font-size: 24px; } dl.kv { grid-template-columns: 1fr; gap: 0 0; } dl.kv dt { margin-top: 8px; } }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
</style>
<main>
  <header>
    <h1>Stage 1 pilot review</h1>
    <p class="lede">The pilot (two windows, six people, four aligned episodes) plus the bulk camera and lidar extraction over all 109 SCAND bags and the matching of STARS people to those tracks. Nothing here is ready for training. The six items below are the checks that need you; the three sections after them show what exists and how each part is made.</p>
  </header>

  <section id="reviews" aria-labelledby="h-rev">
    <h2 id="h-rev">Your checks</h2>
    <div id="review-list" style="display:flex;flex-direction:column;gap:12px"></div>
    <p class="caption" id="review-note">Answers are saved with the page and read back by Claude.</p>
  </section>

  <section id="now" aria-labelledby="h-now">
    <h2 id="h-now">What exists now</h2>
    <div class="facts">
      <div class="fact"><b>109</b><span>SCAND Spot bags inventoried (7.59 h, 100 with a front camera)</span></div>
      <div class="fact"><b>1.08 M</b><span>camera person boxes in 50,916 tracks, with 341,251 head directions</span></div>
      <div class="fact"><b>19.3 M</b><span>lidar pedestrian boxes (score 0.1 or higher) over 271,089 scans</span></div>
      <div class="fact"><b>60 clips</b><span>SocialNav-SUB clips with skeleton and head cues</span></div>
      <div class="fact"><b>__MS_VER__</b><span>of __MS_N__ STARS people verified against a SCAND camera track; __MS_STRONG__ of them strong</span></div>
    </div>
  </section>

  <section id="labels" aria-labelledby="h-labels">
    <h2 id="h-labels">STARS human labels</h2>
    <p>Every STARS episode carries a five-class action label per person, released with its vote probabilities. The labels are used exactly as released. Class order is fixed: avoid, follow, overtake, yield, not_consider.</p>
    <div class="tbl"><table><thead><tr><th>source</th><th>avoid</th><th>follow</th><th>overtake</th><th>yield</th><th>not_consider</th></tr></thead><tbody>
      <tr><td>STARS train (11,185 targets)</td><td>1,044</td><td>803</td><td>37</td><td>19</td><td>9,282</td></tr>
      <tr><td>STARS val (4,046 targets)</td><td>376</td><td>311</td><td>14</td><td>5</td><td>3,340</td></tr>
      <tr><td>SNS robot to person (399)</td><td>54</td><td>27</td><td>3</td><td>6</td><td>309</td></tr>
      <tr><td>SNS person to robot (399)</td><td>55</td><td>0</td><td>2</td><td>2</td><td>340</td></tr>
    </tbody></table></div>
    <p class="caption">STARS counts reproduce the reference counts exactly in both splits. About 83% of training targets are not_consider. The SNS rows are the human questionnaire answers for the 60 clips, which share no recording with STARS train or val.</p>
    <h3 class="sub">How it is made</h3>
    <ol class="pipe">
      <li><div><b>Read the released episodes without changing them</b><span>One JSON per episode under <code>dataset_split/{train,val}/ssub/&lt;rec&gt;_Spot_&lt;k&gt;/</code> with 20 robot rows, the people trajectories, <code>people_action_labels</code> and <code>people_action_probabilities</code>. Module <code>inventory</code>.</span></div></li>
      <li><div><b>Check them against the reference counts</b><span>Fixed class order, unknown labels rejected, per-split counts compared with the expected numbers. Both splits match.</span></div></li>
      <li><div><b>Keep three label families apart</b><span><code>stars_released_action</code> (hard label plus five probabilities), and <code>robot_to_person_action</code> and <code>person_to_robot_action</code> from the SNS answers (<code>q_robot_action_pN</code>, <code>q_person_action_pN</code>). They are never merged.</span></div></li>
      <li><div><b>Write one row per episode and person</b><span>Module <code>manifests</code> writes <code>labels.jsonl</code> with the label, probabilities and source file. Direction fields that cannot be resolved stay marked unresolved.</span></div></li>
      <li><div><b>Audit the splits</b><span>16 recordings sit on both sides of the release split. A recording-grouped split is written next to it. In the legacy evaluation file 25 of 60 samples carry a scene that disagrees with their votes, so that file is not used for linking.</span></div></li>
    </ol>
    <p class="caption">Not reproducible from public material: the rule the STARS authors used to turn votes into the five-class label for training and validation. That is one of the questions for the authors.</p>
  </section>

  <section id="stars-cues" aria-labelledby="h-sc">
    <h2 id="h-sc">Visual cues for STARS people</h2>
    <p>The released STARS trajectory is placed on the real SCAND frames, and each person gets a skeleton, a head direction and a body direction when the image supports them. In the first video the left side is the STARS data as released and the right side is the matched camera frame with the box, skeleton and cue text.</p>
    <video controls preload="none" poster="/_blob/c3b7b6f8f4c85e2f568bf68431b1965d" src="/_blob/b2f6c7c8de97e101438e97020e83594d"></video>
    <p class="caption">STARS training episode <code>67_Spot_0_200</code>, 151 camera frames over 5.03 s. The strip at the bottom shows when each cue is available per person. p78 is a candidate match, p80 is ambiguous.</p>
    <video controls preload="none" poster="/_blob/dd6b7a5d1f90fe5e8c5a53752c34e059" src="/_blob/37260e213b6553574e99630ee885a0d8" style="margin-top:14px"></video>
    <p class="caption">All 60 SocialNav-SUB clips, 10 frames each. Boxes, positions and labels in this video come from SNS. Only the timing comes from the SCAND bags. The cues are mine: <b>__COV_POSE_PCT__%</b> of __COV_N__ person-frames have a skeleton and <b>__COV_FACE_PCT__%</b> have a head direction with a visible face.</p>
    <h3 class="sub">How it is made</h3>
    <ol class="pipe">
      <li><div><b>Find the episode in time</b><span>The 20 robot rows are exact <code>/odom</code> samples. Matching them gives the start sample (893 for this episode), the 5.03 s duration and the nearest <code>/image_raw/compressed</code> frame for each row. Residual 5e-7 m, runner-up 0.076 m. Modules <code>align</code>, <code>bag_cache</code>.</span></div></li>
      <li><div><b>Detect and track people in every frame</b><span>YOLO12m boxes with ByteTrack IDs on the 1280 by 720 frames.</span></div></li>
      <li><div><b>Link each STARS person to a track</b><span>Project the released position into the image with the provided intrinsics and an estimated ground-plane pose, score it against the boxes, and require a margin over the next track. Status is candidate, ambiguous or unmatched; nothing is accepted automatically. Module <code>associate</code>.</span></div></li>
      <li><div><b>Skeleton</b><span>BlazePose heavy on the box crop, 33 keypoints in the HST order (ears are 7 and 8). Module <code>extract_pose</code>.</span></div></li>
      <li><div><b>Head and body direction</b><span>Head yaw needs both ears and a YuNet face score of 0.6 or higher. Ears alone are kept as a weaker flag. Body yaw comes from shoulders and hips. Both are angles in the camera's horizontal plane. There is no gaze.</span></div></li>
      <li><div><b>Store with validity masks</b><span><code>features/&lt;episode&gt;.npz</code> holds keypoints, confidences, yaw, masks and the bag timestamp per frame. Missing is never filled. Module <code>features</code>.</span></div></li>
      <li><div><b>Render for review</b><span>Module <code>compare_video</code> for one STARS episode, <code>sns_video</code> for the 60 clips.</span></div></li>
    </ol>
    <p class="caption">This section shows the pilot episode. Matching all 3,052 episodes is in the next sections.</p>
  </section>

  <section id="bev" aria-labelledby="h-bev">
    <h2 id="h-bev">Bird's-eye view: lidar, tracked lidar and camera</h2>
    <p>Recording 67, from 20 s to 60 s. Panel A is the raw lidar with the detector's boxes for that scan. Panel B is the same boxes with tracking. Panel C is the camera tracks placed on the ground. Grey rings in B and C show where the other sensor sees someone.</p>
    <video controls preload="none" poster="/_blob/721f2bc4bd8654fba628f79f501ccad4" src="/_blob/2fd3d9640fb0e2e0a3cfab81a7aa2cb5"></video>
    <p class="caption">396 frames at 10 fps. One crowded corridor, so it shows the hard case only. Track IDs here come from a quick re-track at score 0.3 or higher and break easily.</p>
    <h3 class="sub">What it shows</h3>
    <div class="tbl"><table><thead><tr><th>finding</th><th>evidence</th></tr></thead><tbody>
      <tr><td>Camera range is longer than lidar range</td><td>10,837 bearing-matched pairs (recordings 67, 101, 24, 25): median +1.64 m at 3 to 6 m, +2.16 m at 6 to 9 m, +1.77 m at 9 to 14 m</td></tr>
      <tr><td>Not explained by the camera being in front</td><td>A forward offset would make camera ranges shorter. Refitting height, pitch and yaw to lidar removes the gap: error on held-out recordings drops from 1.8 m to 0.54 m (details below). Adding a camera offset to that fit gives about 0.2 m forward and no further gain</td></tr>
      <tr><td>Lidar sees behind the robot</td><td>Boxes 2 to 4 m behind, outside the camera view. Real people or false positives is not settled</td></tr>
      <tr><td>Both track sets fragment</td><td>Of 824,430 lidar tracks at score 0.3 or higher, 195,606 have 10 or more boxes</td></tr>
    </tbody></table></div>
    <p class="caption">Sensor placement is not in the bags. The only transform is <code>base_link</code> to <code>velodyne</code> (0.86 m up). The SCAND paper shows the Kinect camera on the same rack below the lidar. Real extrinsics need the Texas Data Repository record or the authors.</p>
    <h3 class="sub">How the lidar tracks are made</h3>
    <ol class="pipe">
      <li><div><b>Read scans and odometry</b><span><code>/velodyne_points</code> (VLP-16, 10 Hz, about 19,500 points) and <code>/odom</code> from each bag. 109 bags, 271,089 scans.</span></div></li>
      <li><div><b>Stack ten sweeps</b><span>Earlier sweeps are moved into the current pose with the odometry, each point keeps its time lag. Ground height is a rolling low percentile of the points within 12 m.</span></div></li>
      <li><div><b>Convert to the detector's convention</b><span>Sensor axes swapped to x right, y forward, and the ground shifted to the nuScenes sensor height.</span></div></li>
      <li><div><b>Detect pedestrians</b><span>VoxelNeXt with the nuScenes weights from the <code>torch-pointcloud</code> package (not CenterPoint, which the package does not ship). Score 0.1 or higher, 3D non-maximum suppression at 0.2. Module <code>lidar_det</code>.</span></div></li>
      <li><div><b>Track</b><span>Nearest-neighbour matching in the odom frame, 1.0 m gate. Result: 19.3 M boxes, 7.2 M at 0.3 or higher, 3.44 M tracks. The bird's-eye video re-tracks at 0.3 or higher with a longer gap.</span></div></li>
    </ol>
    <h3 class="sub">How the camera tracks are made</h3>
    <ol class="pipe">
      <li><div><b>Sample frames</b><span>Every third front-camera frame (10 Hz) in the 100 bags that have one: 241,453 frames. Module <code>bulk</code>.</span></div></li>
      <li><div><b>Detect and track</b><span>YOLO12m and ByteTrack. 1,075,237 boxes in 50,916 tracks.</span></div></li>
      <li><div><b>Place the feet on the ground</b><span>The bottom centre of each box is projected onto the ground plane with the provided intrinsics (fx 623.3, fy 624.9) and an estimated height and pitch. A position counts only if the box is not cut off at the bottom and the range is under 25 m. 986,299 rows qualify. Module <code>calib_k</code>.</span></div></li>
      <li><div><b>Move into the odom frame</b><span>The robot pose at the frame time gives each position in a fixed frame, which is what allows trails and later matching.</span></div></li>
    </ol>
    <p class="caption">The video is made by module <code>bev_video</code>. The lidar detector was only compared with the camera on one 30 s window before the full run, so its quality on SCAND's 16-beam sensor is not validated.</p>
  </section>

  <section id="match" aria-labelledby="h-match">
    <h2 id="h-match">Matching STARS people to SCAND tracks</h2>
    <p>For each released STARS person the matcher looks for the SCAND camera track and lidar track that follow the same path in the same 5 seconds. Only people matched with enough evidence get visual cues. All thresholds were fixed on the 60 SocialNav-SUB clips, where the released box gives an independent person link. No STARS label was used.</p>
    <video controls preload="none" poster="/_blob/ffea321120ab206a61f678ae66c01548" src="/_blob/bf50bb4e4f688a2262baba74f348adb9"></video>
    <p class="caption">16 samples, 20 rows each: 8 verified, 3 probable, 3 ambiguous, 2 lidar candidates. White is the released STARS person, green the matched camera track, orange the matched lidar track, grey dots other lidar boxes. The header shows the label, status and the numbers behind it. Samples were picked to include more non-not_consider labels than the dataset has, so this is not a typical draw.</p>
    <h3 class="sub">Result on all __MS_N__ released people</h3>
    __MS_TBL__
    <p class="caption">All 3,052 episodes were placed in their bags by odometry: 3,027 uniquely, 25 ambiguous (straight or stationary motion), which are quarantined. Verified means the camera and lidar choices agree and the match has a clear margin over the next track. Probable is about 87% precise on SNS and is not used for cues. A lidar candidate is a weak lead (about 60% consistent), never an identity.</p>
    __MS_CLASS__
    <p class="caption">Rare classes survive poorly: only 2 of 51 overtake and 5 of 24 yield people are verified. A held-out evaluation on those classes will be thin. Strong means a second, independent image-space rule picked the same camera track.</p>
    <h3 class="sub">How reliable are the rules? (SocialNav-SUB check)</h3>
    <div class="tbl"><table><thead><tr><th>rule</th><th>people accepted</th><th>precision</th><th>share of linked people found</th></tr></thead><tbody>
      <tr><td>Position rule (verified): path within 3 m, margin 0.3 m, camera and lidar bearings agree</td><td>89</td><td>96.5%</td><td>32.5%</td></tr>
      <tr><td>Image rule: released position falls inside the box, margin, lidar agrees</td><td>69</td><td>89.9%</td><td>26.0%</td></tr>
      <tr><td>Both rules choose the same track (strong)</td><td>49</td><td>100%</td><td>18.5%</td></tr>
      <tr><td>Best track by position alone, no rule</td><td>265</td><td>64%</td><td>100%</td></tr>
      <tr><td>Joint assignment of people to tracks, no rule</td><td>265</td><td>74%</td><td>100%</td></tr>
    </tbody></table></div>
    <p class="caption">265 SNS people have a camera track confirmed by box overlap. Precision here is how often the chosen track is that confirmed track. A 100% on 49 people still leaves a few percent of uncertainty. These numbers come from clips of about 2.6 s with 10 rows; STARS windows are 5 s with 20, which should help, but I have no truth set to measure it.</p>
    <h3 class="sub">How it is made</h3>
    <ol class="pipe">
      <li><div><b>Place the episode in time</b><span>Match the 20 robot rows to the bag odometry. Unique when the best start fits to under 1 mm and every competitor is worse than 1 cm. Module <code>stars_align_all</code>.</span></div></li>
      <li><div><b>Prepare track tables</b><span>Camera tracks with ground positions, and lidar boxes of score 0.3 or higher re-tracked in the odom frame. Modules <code>bulk</code>, <code>tracks</code>.</span></div></li>
      <li><div><b>Score every track against each person</b><span>The released path is moved into the odom frame and compared with each track at the row times: median distance, over at least 5 rows covering half the rows. Module <code>match_core</code>.</span></div></li>
      <li><div><b>Assign people to tracks jointly</b><span>One track per person (Hungarian assignment), so two people cannot claim the same track.</span></div></li>
      <li><div><b>Cross-check with a second sensor and a second rule</b><span>Camera and lidar choices must point the same way from the robot (within 4 degrees on 70% of rows). The image rule checks that the released position lands inside the box.</span></div></li>
      <li><div><b>Fix thresholds on SNS, then run STARS</b><span>Modules <code>validate_sns</code>, <code>match_stars</code>. Nothing is accepted automatically; ambiguous people stay ambiguous.</span></div></li>
      <li><div><b>Export cues and labels</b><span>Per-row camera cues for verified and probable people, released labels untouched, direction unresolved. Module <code>export_matches</code>.</span></div></li>
    </ol>
    <h3 class="sub">Camera calibration refit</h3>
    <div class="tbl"><table><thead><tr><th>camera model</th><th>error against lidar (held-out recordings)</th><th>matching STARS-style positions (SNS joint)</th></tr></thead><tbody>
      <tr><td>Fitted to PHALP: height 1.19 m, pitch 1.3 degrees</td><td>1.8 m median, bias +1.7 m</td><td>74%, 96.5% precise</td></tr>
      <tr><td>Fitted to lidar: height 1.00 m, pitch 1.8 degrees, yaw -0.5 degrees</td><td>0.54 m median, bias near 0</td><td>68%, about 80% precise</td></tr>
    </tbody></table></div>
    <p class="caption">11 thousand unambiguous camera and lidar pairs, even and odd recordings fitted separately. Released PHALP positions sit about 1 m farther out than the lidar-fitted camera positions on 2,204 SNS rows, so the PHALP-compatible model matches STARS better while the lidar-fitted one is the metric one. Matching uses the first; the exported ground positions <code>cam_x_lidarcal</code>, <code>cam_y_lidarcal</code> use the second. Height and pitch trade off against each other, so the 1.0 m should not be read as a measured mount height.</p>
    <p class="caption">The pilot people p78 and p80 stay unmatched: they leave the camera view after about 4 of the 20 rows, below the 5-row minimum. An image-space rule did not rescue such cases; people found by it alone were only 68% right, so it is used as a cross-check, not as a second route to verification.</p>
  </section>

  <section id="assoc" aria-labelledby="h-assoc">
    <h2 id="h-assoc">Who is p78 and p80?</h2>
    <p>Window <code>67_Spot_0_200</code>: 151 camera frames over 5.03 s. Each frame shows every detected person (grey), the two people assigned to a released trajectory (green box with the label), and where the released position projects into the image (red cross). The cross sits below the real feet because the camera model is approximate.</p>
    __IMG_ASSOC__
    <p class="caption">Frames 0, 6, 12, 18, 22, 26 of 150. Both people leave the front camera after about frame 25, because the robot walks past them.</p>
    <div class="grid2" style="margin-top:14px">
      <div class="panel"><h3 style="margin-top:0">p78</h3>__C78__</div>
      <div class="panel"><h3 style="margin-top:0">p80</h3>__C80__</div>
    </div>
    <p class="caption" style="margin-top:10px">p80 stands in a queue of several people at the left edge, so any of them could be the match. It stays ambiguous until you or a tracker with person-level evidence says otherwise.</p>
  </section>

  <section id="cues" aria-labelledby="h-cues">
    <h2 id="h-cues">Visual cues</h2>
    <p>Skeletons are BlazePose keypoints on each person's box. Head direction needs the ears and a detected face. Body orientation comes from shoulders and hips and is the fallback when no face is visible.</p>
    <div class="facts" style="margin-bottom:14px">
      <div class="fact"><b>__COV_POSE_PCT__%</b><span>person-frames with a skeleton, all 60 SNS clips (__COV_POSE__ of __COV_N__)</span></div>
      <div class="fact"><b>__COV_EAR__</b><span>head direction from ears alone. Includes people seen from behind.</span></div>
      <div class="fact"><b>__COV_FACE__ (__COV_FACE_PCT__%)</b><span>head direction with a detected face</span></div>
      <div class="fact"><b>__COV_BODY__</b><span>person-frames with a body orientation</span></div>
    </div>
    __FEAT_TBL__
    <h3>Why ears alone were not enough</h3>
    <p>BlazePose reports nose and eye visibility near 1.0 even for people seen from behind, and a first face detector fired on backs of heads. A second detector (YuNet, score of 0.6 or higher) separates them better. On 42 random head crops I checked by eye it agreed about 90% of the time. That is a rough check, not a labelled benchmark.</p>
    __IMG_P3P4__
    <p class="caption">Clip 101_Spot_1_155, frames 155 to 164. Top row: p3 turns from facing away to facing the camera. Bottom row: p4 stays turned away for four frames, then turns. The number is the face score. These are real head turns that a trajectory alone would miss.</p>
    __IMG_HEADS__
    <p class="caption">Forty-two random head crops from the 60 SNS clips with the face score on each. Look for faces scored low or backs of heads scored high.</p>
    <h3>Skeleton overlays</h3>
    __IMG_SKEL67__
    <p class="caption">67_Spot_0_200, same frames as above. Skeletons are drawn for people with an assigned track only.</p>
    __IMG_SKEL101__
    <p class="caption">101_Spot_1_155 (released boxes), frames 155, 158, 161, 164.</p>
  </section>

  <section id="align" aria-labelledby="h-align">
    <h2 id="h-align">Timing: robot window and camera frames</h2>
    <p>Each STARS episode's 20 robot rows are exact odometry samples taken every 4 to 5 samples, about 3.8 Hz, so one episode covers about 5 seconds. The matching start is unique in all four episodes.</p>
    __ALIGN_TBL__
    <p class="caption">The three validation episodes were chosen by motion type from the STARS rows alone (straight, turning, nearly stationary), before any alignment was run.</p>
    <p style="margin-top:12px">Clip <code>101_Spot_1_155</code>: __SNS_OK__ (worst pixel error __SNS_MSE__). Its first processed frame is odometry sample __SNS_FIRST__, not the start of the bag. The released JPEGs are the original 1280 by 720 bag frames.</p>
    <p>The bags record no calibration for the front camera, so I estimated a ground-plane model from the SNS clips (focal length __CAL_F__ px, camera height __CAL_H__ m). On recordings left out of the fit its horizontal error is a median of __CAL_U__ px (90th percentile __CAL_U90__ px) and its vertical error a median of __CAL_V__ px. Good enough for a prior, not for telling neighbours apart.</p>
  </section>

  <section id="pos" aria-labelledby="h-pos">
    <h2 id="h-pos">Can position alone identify people?</h2>
    <p>I lifted each detection to a robot-frame position with a metric depth model and compared it with the released SNS positions, and with the ground-plane model. SocialNav-SUB reports about 0.67 m for its own tracker. None of these gets close.</p>
    __DL_TBL__
    <p class="caption">Ground-plane model was fitted on these same pairs, so its number is optimistic. The outdoor depth model overestimates range roughly threefold here, which I did not investigate. On the pilot episode both position methods choose the same tracks as the pixel model (p78 to track 1, p80 to track 3), with a small margin for p80.</p>
  </section>

  <section id="splits" aria-labelledby="h-splits">
    <h2 id="h-splits">Train and validation overlap</h2>
    <p>The release split keeps scenes apart but not recordings. __SHARED_N__ recordings appear on both sides, holding __SHARED_EP__ episodes, which is __SHARED_PCT__% of validation. In __GAP_ONE__ of them the train and validation segments are neighbours (segment gap __GAP_MIN__ to __GAP_MAX__), so the same place and people can be on both sides.</p>
    <p>A recording-grouped split keeps every recording on one side: __G_VAL_REC__ validation recordings, __G_TR__ training and __G_VA__ validation episodes. Recordings were ordered by a hash of their id, with no look at labels. All five classes keep support in validation.</p>
    __SUP_TBL__
  </section>

  <section id="open" aria-labelledby="h-open">
    <h2 id="h-open">What is still open</h2>
    <h3>Limits on the labels and cues</h3>
    <ul class="plain">
      <li>Only __MS_VER__ of __MS_N__ STARS people are verified against a camera track, and none is human-checked yet. The rest have no image link and are masked.</li>
      <li>Rare classes are thin: 2 of 51 overtake and 5 of 24 yield people are verified.</li>
      <li>Verified people are not a random sample. They are people the front camera saw for at least 5 rows, so people behind or beside the robot are missing, and the class mix shifts. Follow is 32% verified, overtake 4%.</li>
      <li>Head direction exists for about 38% of verified person-rows (a face has to be visible). Head and body yaw are in the camera plane only. Gaze is not estimated.</li>
      <li>25 episodes are ambiguous by odometry (straight or stationary motion) and are quarantined.</li>
    </ul>
    <h3>Assumed, not tested</h3>
    <ul class="plain">
      <li>STARS person row i is assumed to be at the same time as robot row i. No independent check exists.</li>
      <li>Camera and lidar times are bag receive times. Header stamps and sensor latency were not compared.</li>
      <li>Camera lens distortion is unknown and treated as zero.</li>
      <li>The matching thresholds were fixed on 265 SNS people from 2.6 s clips, using box overlap with my own YOLO tracks as truth. STARS windows come from other recordings and are twice as long.</li>
      <li>The lidar detector was trained on a 32-beam sensor at 1.84 m and is used on a 16-beam sensor at 0.86 m. It was compared with the camera on one 30 s window only.</li>
      <li>There are two camera ground-plane fits, one PHALP-compatible (used to match STARS positions) and one lidar-fitted (metric). Neither is a recorded calibration.</li>
    </ul>
    <h3>Needs the authors or outside data</h3>
    <ul class="plain">
      <li>The camera extrinsics, which the bags do not hold. The Texas Data Repository record may have them.</li>
      <li>The STARS paper says SNS windows are 8 Hz and 2.5 s. The released episodes measure about 3.8 Hz over 5 s.</li>
      <li>The rule that turns votes into the five-class label for training and validation, and the per-episode mapping for <code>combined_v1.h5</code>.</li>
      <li>4D-Humans needs the SMPL model, which only you can register for.</li>
    </ul>
    <h3>Engineering not done</h3>
    <ul class="plain">
      <li>The one-command rebuild still covers the pilot only. The bulk, lidar and matching outputs are not in it.</li>
      <li><code>dataset_schema.md</code> and <code>alignment_audit.md</code> do not describe the matched dataset yet.</li>
      <li>Tests cover the matching core, not the bulk extractor or the lidar detector.</li>
      <li>The recording-grouped split has not been applied to the matched set, and coverage by distance, occlusion and class is not reported for it.</li>
    </ul>
    <p class="caption" style="margin-top:12px">Training waits until the person links are verified.</p>
  </section>
</main>
<script>
(function () {
  var ITEMS = __ITEMS__;
  var list = document.getElementById('review-list'), note = document.getElementById('review-note');
  var state = {}, widgets = {};
  function el(tag, props, kids) { var e = document.createElement(tag); Object.keys(props || {}).forEach(function (k) { if (k === 'text') e.textContent = props[k]; else e.setAttribute(k, props[k]); }); (kids || []).forEach(function (c) { e.appendChild(c); }); return e; }
  ITEMS.forEach(function (it) {
    var q = el('div', { 'class': 'q', text: it.q }), row = el('div', { 'class': 'row' }), st = el('span', { 'class': 'state', text: 'Not answered yet' });
    var btns = it.opts.map(function (o) { var b = el('button', { type: 'button', 'aria-pressed': 'false', text: o[1] }); b.dataset.value = o[0]; return b; });
    btns.forEach(function (b) { row.appendChild(b); });
    var ta = el('textarea', { id: 'note-' + it.id, placeholder: 'Optional note', 'aria-label': 'Note for: ' + it.q });
    var save = el('button', { type: 'button', text: 'Save note' });
    var box = el('div', { 'class': 'review' }, [q, row, ta, el('div', { 'class': 'row' }, [save, st])]);
    list.appendChild(box); widgets[it.id] = { btns: btns, ta: ta, st: st, save: save };
  });
  function paint(id, d) {
    var w = widgets[id]; if (!w) return; var v = d && d.verdict;
    w.btns.forEach(function (b) { b.setAttribute('aria-pressed', b.dataset.value === v ? 'true' : 'false'); });
    if (d && document.activeElement !== w.ta) w.ta.value = d.note || '';
    w.st.textContent = d ? 'Saved ' + (d.at ? new Date(d.at).toLocaleString() : '') : 'Not answered yet';
  }
  function lock(msg) { note.textContent = msg; Object.keys(widgets).forEach(function (id) { var w = widgets[id]; w.btns.forEach(function (b) { b.disabled = true; }); w.ta.disabled = true; w.save.disabled = true; }); }
  var cur = {};
  function write(db, id, patch) {
    var w = widgets[id], d = Object.assign({}, cur[id] || {}, patch, { at: new Date().toISOString() });
    w.st.textContent = 'Saving...';
    return db.collection('reviews').doc(id).set({ verdict: d.verdict || null, note: d.note || '', at: d.at }).catch(function (e) { w.st.textContent = 'Could not save (' + ((e && e.code) || 'error') + ')'; });
  }
  window.claude.use('db').then(function (db) {
    if (!db) { lock('Saving is not available in this view. Open the page signed in to answer.'); return; }
    ITEMS.forEach(function (it) {
      var w = widgets[it.id];
      w.btns.forEach(function (b) { b.addEventListener('click', function () { write(db, it.id, { verdict: b.dataset.value, note: w.ta.value }); }); });
      w.save.addEventListener('click', function () { write(db, it.id, { note: w.ta.value }); });
    });
    db.collection('reviews').onSnapshot(function (snap) { snap.docs.forEach(function (doc) { cur[doc.id] = doc.data(); paint(doc.id, doc.data()); }); }, function (e) { lock('Saved answers could not be loaded (' + ((e && e.code) || 'error') + ').'); });
  }).catch(function () { lock('Saving is not available in this view.'); });
})();
</script>
"""

if __name__ == "__main__":
    main()
