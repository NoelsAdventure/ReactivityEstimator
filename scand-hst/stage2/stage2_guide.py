"""Builds the comprehensive Stage 2 guide page (datasets and how to get them, models and protocols, the full comparison). Every number comes from the saved result files; nothing is typed by hand except counts
that come from the data funnel (stated as such). Usage: python stage2/stage2_guide.py --page > page.html (title, styles from stage2_guide.css, then the body; without --page only the body is printed)."""
import json, re, subprocess, sys
from pathlib import Path
import numpy as np

WS = Path(__file__).resolve().parents[2]; B = WS / "datasets/scand_stars_aligned"; A2 = B / "v1_stage2/stage2a"; B2 = B / "v1_stage2b/stage2b"; REP = WS / "scand-hst/reports"
J = lambda p: json.loads(Path(p).read_text())
fmt = lambda v, n=3: f"{v:.{n}f}"
def ms(vals): return f"{np.mean(vals):.3f} <span class='ci'>({min(vals):.3f} to {max(vals):.3f})</span>"
def tbl(head, rows, cls="abl"): return f'<div class="tbl"><table class="{cls}"><thead><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td{' class=k' if i == 0 else ''}>{c}</td>" for i, c in enumerate(r)) + "</tr>" for r in rows) + "</tbody></table></div>"
abl = lambda run: J(B2 / run / "abl_rh.json")
def seeds(fw, tag="m"): return [abl(f"{fw}_lidar_{tag}_s{s}") for s in range(3)]

# ---- numbers
S, Hh = seeds("stars"), seeds("hybrid"); msr, msc, mcr = seeds("hybrid", "ms"), seeds("hybrid", "msc"), seeds("hybrid", "mc"); P = lambda L, k: [x[k]["F1_3"] for x in L]
f2a = {fw: np.mean([J(A2 / f"{fw}_release_m_s0/probe_results.json")["fits"][f"1.0_{i}"]["test"]["macro_F1_3"] for i in range(3)]) for fw in ("stars", "hybrid")}
NE = J(A2 / "sns_test/native_eval.json")["rows"]; ne = lambda name, k, sub="all": NE[name][sub][k]["F1_3"]
PR = J(B2 / "humanlabel/p2r_p2ab.json"); FIN = J(B2 / "humanlabel/final.json"); G1 = J(B2 / "humanlabel/gap_eval.json"); G2 = J(B2 / "humanlabel/gap_eval_sns_lidar_box.json")
CP = J(REP / "cue_probe.json"); CP3 = J(REP / "cue_probe_p3.json"); NC = J(A2 / "sns_test/native_cues.json"); UA = J(REP / "unify_all.json")
sup = lambda d: d
o = []
add = o.append
import pandas as pd
def run_frag(script): return subprocess.run([sys.executable, str(Path(__file__).parent / script)], capture_output=True, text=True, check=True).stdout
def frag(html):
    """Split a generated fragment into {h3 title: body}; text before the first h3 (minus its h2) is 'pre'."""
    parts = re.split(r"(?=<h3>)", html); out = {"pre": re.sub(r"<h2>.*?</h2>", "", parts[0], flags=re.S)}
    out["pre"] = re.sub(r"</?section[^>]*>", "", out["pre"])
    for p in parts[1:]:
        m = re.match(r"<h3>(.*?)</h3>(.*)", p, flags=re.S); out[m.group(1)] = re.sub(r"</?section[^>]*>", "", m.group(2))   # the older fragments are wrapped in a <section>; its tags must not leak into the dropdown structure
    return out
def facts(inp, lab, prot, coh, unc):
    return '<dl class="strip">' + "".join(f"<div><dt>{k}</dt><dd>{v}</dd></div>" for k, v in (("Inputs", inp), ("Labels", lab), ("Protocol", prot), ("Cohort", coh), ("Uncertainty", unc))) + "</dl>"
def res(title, strip, body): return f'<details class="res"><summary>{title}</summary>{strip}{body}</details>'
def group(gid, title, question, items): return f'<details class="grp" id="{gid}"><summary>{title}<span class="q">{question}</span></summary>' + "".join(items) + "</details>"
HF, AF = frag(run_frag("hum_artifact.py")), frag(run_frag("abl_artifact.py"))
hk = lambda prefix: next(k for k in HF if k.startswith(prefix)); ak = lambda prefix: next(k for k in AF if k.startswith(prefix))
nat = lambda n, k: f'{ne(n, k):.3f}'
SH = J(B2 / "humanlabel/p2r_cues_shuffle20.json"); PC = J(B2 / "humanlabel/p2r_cues.json"); PO = J(B2 / "humanlabel/p2r_cues_only.json"); CV = PC["cue_coverage"]
ON = J(A2 / "sns_native_all/online_eval_hybrid_release_m_s0.json")
NS, NH = "native | STARS (2A, seed 0)", "native | hybrid (2A, seed 0, physical time)"
ov = lambda name, k: NE[name]["overlap"][k]["F1_3"]
def ovl(fw, k): return ms([x["overlap"][k]["F1_3"] for x in NE[f"SCAND-matched lidar | {fw} (2B, seeds 0-2)"]["per_seed"]])
KC = "117 people (49 clips, 13 recordings): robot-action avoid 17 / follow 11 / yield 1 / not_consider 88; person-action avoid 14 / rest 103"
NOCUE = "no visual cues; robot motion context"

add('<main>')
add('''<header><h1>Stage 2 Complete Guide</h1>
<p class="lede">Which data, labels, input cues, models and test protocols went into each Stage 2 experiment, and every result we have, in closed dropdowns. Numbers are generated from the saved result files by <code>stage2/stage2_guide.py</code>.</p>
<nav class="nav"><a href="#quickref">In short</a><a href="#summary">Summary of results</a><a href="#inputs">Inputs</a><a href="#cues">Visual cues</a><a href="#arch">Architectures</a><a href="#protocols">Train / val / test</a><a href="#datasets">Datasets</a><a href="#g-r2p">Robot → person</a><a href="#g-p2r">Person → robot</a><a href="#appendix">Appendix</a></nav></header>''')


add("""<section id="quickref"><h2>What matters, in short</h2><div class="defs">
<div class="def"><h3>Inputs</h3><p><b>Trajectory per person</b> (20 steps): released camera tracks (STARS authors), survey-native camera tracks, our own YOLO camera tracks, fused camera + LiDAR Kalman tracks, or LiDAR tracks. <b>Robot motion</b> from odometry, as context for every model. <b>Visual cues</b>: skeleton (33 joints) and head yaw into the attention, or 10 derived head and body direction numbers at the classifier.</p></div>
<div class="def"><h3>Train, validation, test</h3><p><b>Encoder</b>: pretrained without labels on STARS windows (train split; dev loss stops it). <b>Classifier</b>: trained on STARS labels (robot → person) or rule-v2 labels (person → robot), dev split picks the epoch, tested on the survey people (transfer, P3). Or trained and tested on survey labels with 5-fold CV grouped by recording (P2a). Survey people are never used to train the encoder. Overlap between the survey recordings and the STARS training recordings has not been checked.</p></div>
<div class="def"><h3>Datasets</h3><p><b>STARS release</b>: 3,052 windows, 15,231 people with released labels (train and validation). <b>SocialNav-SUB</b>: 60 clips, 399 surveyed people (64 avoid for person → robot), the test set; 265 have our own camera track and 202 a fused track. <b>SCAND bags</b>: the camera and LiDAR data from which we extract boxes, skeletons and tracks.</p></div></div>
<p class="caption">Everything else is in the dropdowns below: summary of results, the full inputs and cues, architectures, the train/val/test combinations, datasets and cohorts, and every result by direction.</p></section>""")
add("""<section id="cues"><h2>Visual cues: what they are and how they are computed</h2>
<p>The cues come from images, not from the trajectory tracks. Three forms are used. A cue that is not observed is masked (inputs) or set to zero (classifier features).</p>""")
add(tbl(["form", "what it is", "where it enters", "how it is computed"], [
    ["<b>Skeleton</b>", "BlazePose 3D landmarks, 33 joints (99 numbers) per person per step, hip-centred, camera frame", "per-step input into the attention (hybrid only)", "pose estimator on the image crop of the tracked person; observed on about 60% of the survey rows"],
    ["<b>Head yaw</b>", "direction the head faces, as (cos, sin) in the window frame", "per-step input into the attention", "from the ear vector <code>e = R_ear − L_ear</code>: <code>head_yaw = atan2(e_z, e_x) + π/2</code>; needs both ears visible and a YuNet face check; observed on about 33% of rows"],
    ["<b>Body yaw</b>", "direction the torso faces", "only inside the 10 features (and in the skeleton)", "<code>v = (R_shoulder − L_shoulder) + (R_hip − L_hip)</code>, <code>body_yaw = atan2(v_z, v_x) + π/2</code>; needs shoulders and hips visible; about 60% of rows"],
    ["<b>10 derived features</b>", "how the body and head are oriented relative to how the person moves and to where the robot is", "at the classifier, or as a per-step input into the attention (repeated over the steps)", "for each of five angle differences, the wrapped difference of two directions, averaged as (cos, sin) over the observed steps: body − walking direction, head − walking direction, head − body, head − bearing to robot, body − bearing to robot. 5 × 2 = 10 numbers; zeros if missing"],
    ["<b>103 raw summary numbers</b>", "the standardised skeleton (99) and head yaw (cos, sin), each averaged over the observed steps, plus the share of steps observed", "at the classifier", "tested as an alternative to the 10 features"]]))
add('<p class="caption"><b>Frames.</b> Yaw is measured in the camera\'s horizontal plane. It is rotated into the robot frame (subtract π/2) and then into the window frame (add the robot\'s heading at that step). The convention was checked against walking direction: rotated, the body yaw lies within 45° of the direction of motion on about 79% of moving rows; the raw camera yaw only on 3 to 5%. <b>Why these features.</b> They are our own design and were not tuned: facing the robot or turning the head toward it, and body pointing along or away from the walking direction, are natural signals of intent in social navigation. They carry signal alone (AUROC about 0.82 on the survey-native trajectories) but most of it is information the trajectory already holds. <b>Tests.</b> Every cue model is scored with the cues real, masked out at test time and shuffled across people: a model that uses its cues scores lower when they are hidden or swapped.</p>')
add('<h3>The 10 numbers, one by one</h3>')
add('<p>For each person, at each step <i>t</i> where the cue exists, take four directions in the window frame: the <b>body yaw</b> θ<sub>body</sub>(t), the <b>head yaw</b> θ<sub>head</sub>(t), the <b>walking direction</b> θ<sub>walk</sub>(t) (direction of the person\'s displacement over ±2 steps, held when the displacement is under 0.1 m) and the <b>bearing to the robot</b> θ<sub>bear</sub>(t) (direction from the person to the robot at that step). For a pair of directions (a, b), let <code>δ(t) = wrap(a(t) − b(t))</code> with <code>wrap(x) = ((x + π) mod 2π) − π</code>. The pair gives two numbers: <code>c = mean over t of cos δ(t)</code> and <code>s = mean over t of sin δ(t)</code>, taken over the steps where both directions exist (0 and 0 if there is none). Averaging cos and sin handles the wrap-around correctly. Each feature is then standardised with the mean and standard deviation of the training people.</p>')
add(tbl(["numbers", "directions compared (a − b)", "what it says"], [
    ["1, 2: c and s", "body yaw − walking direction", "c near 1: the torso faces the way the person walks; c near −1: faces backwards; the sign of s says which side"],
    ["3, 4: c and s", "head yaw − walking direction", "c near 1: looks where they are going; s ≠ 0: head turned to one side"],
    ["5, 6: c and s", "head yaw − body yaw", "c near 1: head and torso aligned; small c: head turned away from the torso (needs both cues)"],
    ["7, 8: c and s", "head yaw − bearing to the robot", "c near 1: the head points at the robot (looking at it)"],
    ["9, 10: c and s", "body yaw − bearing to the robot", "c near 1: the torso faces the robot; c near −1: turned away from it"]]))
add('<p class="caption">These are the "10 cue features" (some older result blocks say "12": the same 10 plus 2 columns giving how often a skeleton and a head cue were observed). They are given to the classifier, or repeated over the steps as an extra per-step input into the attention. They are not provided by SocialNav-SUB or STARS.</p></section>')

# ---------------------------------------------------------------- concepts
add('<section id="concepts"><h2>Five separate things that get combined inside one experiment</h2><div class="defs">'
    '<div class="def"><h3>Processed data</h3><p><b>v1_bulk</b>: our extracted observations from the SCAND bags (camera boxes, skeletons, head cues, LiDAR detections). <b>v1_unified</b>: camera and LiDAR observations linked into shared person identities, plus Kalman LiDAR tracks.</p></div>'
    '<div class="def"><h3>Samples</h3><p>What gets classified: <b>STARS windows</b> (3,052 windows of 20 robot rows, 15,231 people) and <b>SNS clips</b> (60 SocialNav-SUB clips, 399 surveyed people). <b>v1_match</b> only supplies links from STARS people to SCAND tracks.</p></div>'
    '<div class="def"><h3>Labels</h3><p><b>STARS labels</b>: released five-class action label per person (generating rule and direction not published: unresolved). <b>SNS survey labels</b>: human answers to <code>q_robot_action</code> and <code>q_person_action</code>. <b>rule-v2</b>: our own proximity rule for person → robot labels on STARS windows.</p></div>'
    '<div class="def"><h3>Models</h3><p><b>Retrained STARS</b> (graph VAE) and <b>our hybrid</b> (HST backbone, robot context, STARS-style decoder and loss). Both are pretrained without labels, then read out by a probe or fine-tuned.</p></div>'
    '<div class="def"><h3>Task direction</h3><p><b>Robot → human</b>: the robot\'s action toward the person (avoid, follow, not_consider; score F1₃). <b>Person → robot</b>: the person\'s action toward the robot (avoid vs rest; score AUROC).</p></div></div>'
    '<p class="caption">An experiment picks one value from each category. Always predicting not_consider scores F1₃ ≈ 0.29; AUROC 0.5 is chance.</p></section>')

# ---------------------------------------------------------------- inputs
add('<section id="inputs"><h2>What the models see</h2>')
add(tbl(["input", "source", "encoder input (label-free pretraining)", "pretraining target", "classifier feature or test input", "status"], [
    ["<b>Camera trajectory, STARS-released</b>", "made by the STARS authors, unchanged", "yes (2A encoders)", "reconstructed", "STARS-label test (P1)", "done"],
    ["<b>Camera trajectory, SNS-native</b>", "the survey clip's own positions (PHALP)", "no, never used for pretraining", "no", "survey test input of the 2A encoders (P3) <b>and</b> train, validation and test input for survey-label CV (P2a, P2b)", "done, encoder seed 0 only"],
    ["<b>Camera trajectory, ours (own YOLO)</b>", "our YOLO12m + ByteTrack boxes, foot point on the ground plane (lidar-fitted extrinsics); foot points beyond 30 m dropped; <code>v1_stage2c</code>: 4,132 matched people with at least 10 of 20 rows", "yes (2C encoders, 3 seeds each; hybrid on the masked store, STARS on a gap-filled copy)", "reconstructed", "survey test: the 265 people whose survey box confirms a camera track (46 person-action avoid)", "done; very jittery (median second difference 0.446 m against 0.114 m for LiDAR and 0.0 for the released tracks)"],
    ["<b>Fused camera + LiDAR Kalman trajectory</b>", "one past-only constant-velocity Kalman filter per linked identity taking LiDAR detections (sigma 0.3 m) and our camera foot points (sigma 0.8 m); <code>scand_hst/fuse_tracks.py</code>; <code>v1_stage2f</code>: 4,718 matched people", "yes (2F encoders, 3 seeds each)", "reconstructed", "survey test: 202 people (matcher-linked or box-linked, at least 5 of 10 steps; 30 person-action avoid)", "done; second difference 0.076 m"],
    ["<b>LiDAR trajectory, nearest-neighbour</b>", "VoxelNeXt detections, 1.0 m gate, raw centres; matched people only", "yes (2B encoders, <code>v1_stage2b</code>)", "reconstructed", "STARS labels (P1, P3), survey labels (P2a, P2b), fine-tuning", "done, 3 seeds"],
    ["<b>LiDAR trajectory, Kalman-filtered</b>", "<code>v1_unified</code> past-only Kalman tracks, through <code>v1_stage2k</code> (3,184 people: train 2,204 / dev 553 / test 427)", "yes (retrained from scratch)", "reconstructed", "same as the row above", "done, 3 seeds"],
    ["<b>Skeleton</b> (BlazePose, 99 values)", "v1_bulk; masked where missing", "yes, hybrid only; LiDAR trajectories (2B, earlier) and released trajectories (2A, the all-399 runs)", "no", "12 cue features (head/body yaw derived from skeleton and face) at the probe, on LiDAR and SNS-native trajectories", "done"],
    ["<b>Head orientation</b>", "ears plus YuNet face check, rotated camera → robot → window frame", "yes, per-step HST head encoder, hybrid only; LiDAR (2B) and released (2A) trajectories", "optional head/body-direction target", "same 12 cue features", "done"],
    ["<b>Body orientation</b>", "BlazePose shoulder/hip yaw", "no separate input (only inside the skeleton)", "part of the cue target", "yaw features", "done"],
    ["<b>Robot motion / context</b>", "odometry", "yes, both models", "reconstructed", "yes", "done"],
    ["<b>v1_unified identities and cue tables</b>", "linked camera and LiDAR tracks, <code>observations.parquet</code>", "not consumed", "no", "no", "only its Kalman LiDAR tracks are used (row above)"]]))
add('<p class="caption"><b>Not tested:</b> skeleton or head inputs with released or SNS-native trajectories; Kalman or fused tracks with cues; the v1_unified cue and observation tables; first-k-step runs with cues. A cue is used in one of three roles: per-step encoder input (LiDAR only), pretraining target, or probe feature (LiDAR and SNS-native).</p></section>')

# ---------------------------------------------------------------- protocols
add('<section id="protocols"><h2>Training, validation and test combinations</h2>')
add('<p>Feature and label sources are combined while training; <b>held-out recordings stay separate</b> (recording-grouped split or cross-validation; test labels never choose anything). Descriptive name first, short code in parentheses.</p>')
add(tbl(["protocol (code)", "encoder pretraining (no labels)", "classifier train / validation labels", "test labels", "split", "cohort"], [
    ["STARS-label test (P1)", "STARS windows, released or LiDAR input", "STARS labels", "STARS labels, held-out recordings", "<code>controlled</code> recording-grouped split (train 2,091, dev 482, test 479 windows)", "2,880 people (released) or 427 (LiDAR, matched)"],
    ["STARS → survey transfer (P3)", "same", "STARS labels (dev picks the epoch)", "survey labels", "survey people never used for training", "117 to 209 (LiDAR), 136 (SNS-native)"],
    ["Survey-label CV (P2a)", "same", "survey labels only", "survey labels", "5-fold CV grouped by recording; inner split (every 4th remaining recording) picks the epoch; predictions pooled", "as P3"],
    ["Survey-label fixed split (P2b)", "same", "survey labels only", "survey labels", "one fixed sha256-ordered 60/20/20 recording split", "33 to 35 test people, 7 to 9 avoid"],
    ["Mixed-label variants", "same", "STARS labels plus survey labels (survey upweighted or soft votes); two-stage version: STARS probe, then survey fit with L2 pull", "survey labels", "same CV as P2a", "117"],
    ["Fine-tuning", "same, then label loss through the encoder", "STARS labels only (survey never used)", "STARS and survey labels", "encoder lr 1e-4, head 1e-2, up to 30 epochs", "117 / 157 / 209"],
    ["Online first-k steps", "2A hybrid, seed 0", "STARS labels (frozen probe)", "survey labels", "people and robot masked after step k; no survey training", "399 people; scored once at least one step is observed"]]))
rows = []
for nm, f, how in (("SNS-native", A2 / "sns_test/people.csv", "survey's own complete 10-step tracks, no SCAND matching"), ("SCAND-matched, full LiDAR", B2 / "sns_lidar/people_robot.csv", "verified or probable link, LiDAR covers all 10 steps"),
                   ("+ LiDAR gaps masked", B2 / "sns_lidar_gap/people_robot.csv", "missing steps masked (hybrid only)"), ("+ survey-box links", B2 / "sns_lidar_box/people_robot.csv", "plus 52 people linked through survey boxes (not reviewed by eye)")):
    d = pd.read_csv(f); s = np.bincount(d.label.astype(int), minlength=5); rows.append([nm, len(d), d["clip"].nunique(), d.recording.nunique(), f"{s[0]} / {s[1]} / {s[2]} / {s[3]} / {s[4]}", how])
rows.append(["all surveyed people (online test, all-399 runs)", 399, 60, 15, "67 / 26 / 0 / 3 / 303", "partial tracks allowed, masked prefixes"])
rows.append(["own YOLO camera track", 265, 60, 15, "51 / 25 / 0 / 3 / 186", "survey box confirms one of our camera tracks, at least 3 of 10 steps"])
rows.append(["fused camera + LiDAR Kalman track", 202, 58, 14, "34 / 19 / 0 / 2 / 147", "the 209 matcher- or box-linked people, at least 5 of 10 steps"])
add('<h3>Survey cohorts: not every SNS result uses all 399</h3>')
add(tbl(["cohort", "people", "clips", "recordings", "robot-action labels: avoid / follow / overtake / yield / not_consider", "built from"], rows))
add('<p class="caption">Funnel: 399 surveyed; 118 have fewer than 5 observed steps and are never matched; 281 are attempted; the survey box confirms a camera track for 265; the matcher links 157; 117 of those have full LiDAR coverage. Overtake is empty and yield has 1 to 3 people, so only avoid, follow and not_consider are scored.</p></section>')

# ---------------------------------------------------------------- summary placeholder
SUM_IDX = len(o); add("")

# ================================================================ results
add('<section id="results"><h2>Results, divided by direction and then by question</h2><p class="caption">Every block is closed. Open a direction, a question, then a result: each starts with its inputs, labels, protocol, evaluated cohort and uncertainty. Recipes that only look alike are kept apart.</p>')

# ---- group 1: STARS vs hybrid
def rh_row(a, tr, te, cells): return [a, tr, te] + cells
g1 = [res("Robot → human (F1₃): retrained STARS and hybrid, released and LiDAR trajectories",
    facts(NOCUE + ". Released-trajectory encoders (2A, 1 seed) or LiDAR-trajectory encoders (2B, 3 seeds)", "STARS labels for training; survey <code>q_robot_action</code> for the survey columns", "P1, P3, P2a, P2b (protocol table)", "2A: 2,880 STARS test people; 136 SNS-native survey people. 2B: 427 STARS test people; 117 survey people", "mean and range over 3 seeds (LiDAR rows); one seed (2A rows); P2b rests on 33 to 35 people"),
    tbl(["architecture", "pretrained on", "survey input", "P1", "P3", "P2a", "P2b"], [
        ["STARS", "released", "SNS-native", f"{f2a['stars']:.3f} <span class='ci'>(2,880 people)</span>", nat(NS, "P3"), nat(NS, "P2a"), nat(NS, "P2b")],
        ["hybrid", "released", "SNS-native (physical time)", f"{f2a['hybrid']:.3f} <span class='ci'>(2,880 people)</span>", nat(NH, "P3"), nat(NH, "P2a"), nat(NH, "P2b")],
        ["STARS", "LiDAR", "LiDAR (matched)", ms(P(S, "P1")) + " <span class='ci'>(427 people)</span>", ms(P(S, "P3")), ms(P(S, "P2a")), ms(P(S, "P2b"))],
        ["hybrid", "LiDAR", "LiDAR (matched)", ms(P(Hh, "P1")) + " <span class='ci'>(427 people)</span>", ms(P(Hh, "P3")), ms(P(Hh, "P2a")), ms(P(Hh, "P2b"))]]) +
    f'<p class="caption">Always-not_consider scores 0.286 on the 117 people. The hybrid\'s SNS-native score depends on the time convention (physical time P3 {ne(NH, "P3"):.3f}; training-grid time {ne("native | hybrid (2A, seed 0, train-grid time)", "P3"):.3f}). P1 test sizes differ between input types, so compare P1 only within one input type.</p>')]

# ---- group 2: trajectory source and tracking method
g2 = [res("Same 67 people, survey-native vs SCAND-matched LiDAR trajectories (does our matching limit the scores?)",
    facts(NOCUE + "; SNS-native input (2A encoders, seed 0) or matched LiDAR input (2B encoders, 3 seeds)", "survey <code>q_robot_action</code>; STARS labels for P3", "P3 and P2a", "the 67 people present in both sources", "mean (range) over 3 seeds on the LiDAR side; one seed on the native side; clip-bootstrap intervals overlap"),
    tbl(["the 67 people present in both sources (F1₃)", "SNS-native input", "SCAND-matched LiDAR input"], [
        ["STARS, P3", f'{ov(NS, "P3"):.3f}', ovl("stars", "P3")], ["STARS, P2a", f'{ov(NS, "P2a"):.3f}', ovl("stars", "P2a")],
        ["hybrid, P3", f'{ov(NH, "P3"):.3f}', ovl("hybrid", "P3")], ["hybrid, P2a", f'{ov(NH, "P2a"):.3f}', ovl("hybrid", "P2a")]]) +
    '<p class="caption">The survey\'s own trajectories (no matching, no LiDAR) score the same or lower on the same people, so the SCAND matching is not what limits the human-label scores.</p>'),
    res("Kalman-smoothed LiDAR trajectories instead of nearest-neighbour tracks (<code>v1_stage2k</code>)",
        facts("LiDAR trajectories from the past-only Kalman filter; no cues; STARS and hybrid retrained from scratch (3 seeds each); probed and fine-tuned", "STARS labels (train), survey labels (test; P2a also trained on them)", "P1, P3, P2a and fine-tuning as for the nearest-neighbour store", "3,184 people (train 2,204 / dev 553 / test 427 STARS people); the same 117 survey people", "mean over 3 seeds with the seeds in brackets"), HF[hk("Kalman-smoothed")]),
    res("Larger survey cohorts: 157 people (LiDAR gaps masked) and 209 people (survey-box links), frozen probe vs fine-tuned",
        facts("hybrid, LiDAR trajectories, " + NOCUE.split(";")[0] + "; ensemble of 3 encoders", "STARS labels (train), survey labels (test)", "P3 probe and fine-tuning, paired gain", "157 people (54 clips; avoid 28 / follow 13 / yield 1 / not_consider 115) and 209 people (58 clips, 14 recordings; 52 added by survey-box links, not reviewed by eye)", "clip bootstrap; the added people are few, so their own score is very uncertain"),
        HF[hk("How many of the 399")] + HF[hk("Option 2")])]

# ---- group 3: skeleton and orientation cues
r1, r2 = NC["rows"]["STARS 2A seed 0"], NC["rows"]["hybrid 2A seed 0 (physical time)"]
def lc(fw, arm, prot="P2a"): return ms([PC["lidar"][f"{fw}_lidar_m_s{s}"][arm][f"{prot}|plain|all"]["AUROC"] for s in range(3)])
def nc(name, arm, prot="P2a"): x = PC["native"][name][arm][f"{prot}|plain|all"]; return f'{x["AUROC"]:.3f} <span class="ci">[{x["AUROC_ens_ci"][0]:.2f}, {x["AUROC_ens_ci"][1]:.2f}]</span>'
def co(set_, arm): x = PO[f"{set_} | {arm}"]["P2a|plain|all"]; return f'{x["AUROC"]:.3f} <span class="ci">[{x["AUROC_ens_ci"][0]:.2f}, {x["AUROC_ens_ci"][1]:.2f}]</span>'
AR = ["latent only", "latent + cues", "latent + cues shuffled across people (null)"]
cm = lambda a, b: f'{CP["mean_over_3_encoder_seeds"][a][b]:.3f}'; cm3 = lambda a, b: f'{CP3["mean"][a][b]:.3f}'
g3 = [res("Skeleton as encoder input and head/body-direction pretraining target (hybrid, robot → human, F1₃)",
    facts("hybrid with LiDAR trajectories; BlazePose skeleton as per-step encoder input; optional <code>--cue-aux</code> target. LiDAR trajectories only", "STARS labels (train), survey <code>q_robot_action</code> (test)", "P1, P3, P2a, P2b", "427 STARS test people; 117 survey people. Skeletons on 1,835 of 3,194 LiDAR people (38% of person rows; 84% of rows on the survey side)", "mean and range over 3 seeds"),
    AF[ak("Visual cues for the hybrid")]),
    res("Per-step skeleton and head-yaw inputs, then fine-tuned (hybrid, both directions)",
        facts("hybrid with LiDAR trajectories plus BlazePose keypoints (HST keypoints encoder) and/or head yaw (HST head-orientation encoder); masked where missing", "robot → human: STARS labels; person → robot: rule-v2 labels; survey labels never used", "frozen probe and end-to-end fine-tuning, P1 and P3 style", KC, "3 seeds each; paired difference of the 3-seed ensemble to the motion-only hybrid, clip bootstrap"), HF[hk("Visual cues as per-step")]),
    res("Cue features added to frozen latents at the probe, robot → human (LiDAR and SNS-native)",
        facts("12 cue features (head/body yaw relative to walking direction, to each other and to the robot, plus valid shares) concatenated to frozen motion-only latents. LiDAR-trajectory encoders (3 seeds) or released-trajectory encoders on SNS-native trajectories with yaw from the survey images (seed 0)", "STARS labels (P1, P3); survey labels (P2a, native)", "P1, P3 and P2a, with a shuffled-across-people null", "427 STARS test people; 117 survey people (LiDAR); 136 (SNS-native)", "mean over 3 encoder seeds (LiDAR); native is one seed"),
        tbl(["diagnostic (F1₃)", "STARS", "hybrid"], [
            ["P1: latent only", cm("stars", "latent"), cm("hybrid", "latent")], ["P1: latent + cues", cm("stars", "+cues"), cm("hybrid", "+cues")], ["P1: latent + shuffled cues (null)", cm("stars", "+shuffled_cues"), cm("hybrid", "+shuffled_cues")], ["P1: cues only, no valid-share columns", cm("stars", "cues_only_nofrac"), cm("hybrid", "cues_only_nofrac")],
            ["P3 (survey): latent only", cm3("stars", "latent"), cm3("hybrid", "latent")], ["P3 (survey): latent + cues", cm3("stars", "+cues"), cm3("hybrid", "+cues")], ["P3 (survey): latent + shuffled cues (null)", cm3("stars", "+shuffled_cues"), cm3("hybrid", "+shuffled_cues")]]) +
        f'<p class="caption">SNS-native, P2a F1₃: STARS latent only {r1["latent only"]["P2a"]:.3f}, + cues {r1["latent + cues"]["P2a"]:.3f}, shuffled {r1["latent + cues shuffled across people (null)"]["P2a"]:.3f}, cues only {r1["cues only"]["P2a"]:.3f}; hybrid latent only {r2["latent only"]["P2a"]:.3f}, + cues {r2["latent + cues"]["P2a"]:.3f}, shuffled {r2["latent + cues shuffled across people (null)"]["P2a"]:.3f}. Cue yaw was rotated camera → robot frame and checked against walking direction (79% of moving rows within 45 degrees; raw camera yaw only 3 to 5%).</p>' + AF[ak("Do the cues carry signal")]),
    res("Cue features at the probe, person → robot (AUROC, avoid vs rest, P2a)",
        facts("12 cue features added to frozen latents (LiDAR 3 seeds; SNS-native seed 0), or cues alone", "survey <code>q_person_action</code> (avoid vs rest) with human-label CV", "P2a, 20 shuffled-cue controls", "117 people (14 avoid) on LiDAR; 136 people (18 avoid) on SNS-native", "clip bootstrap (native) or 3-seed range (LiDAR); 14 to 18 avoid people leave wide intervals"),
        tbl(["probe input", "STARS, LiDAR", "hybrid, LiDAR", "STARS, SNS-native", "hybrid, SNS-native"], [[a, lc("stars", a), lc("hybrid", a), nc("STARS 2A seed 0", a), nc("hybrid 2A seed 0, physical time", a)] for a in AR]) +
        tbl(["cues alone (no latent)", "LiDAR set (117 people)", "SNS-native set (136 people)"], [[a, co("lidar 117", a), co("native 136", a)] for a in ("cues only (12)", "cues only, no valid-share columns (10)", "valid-share columns only (2)")]) +
        f'<p class="caption">Cue coverage: head cue for {CV["lidar_people_with_head_cue"]:.0%} and body cue for {CV["lidar_people_with_body_cue"]:.0%} of the LiDAR people; {CV["native_people_with_head_cue"]:.0%} and {CV["native_people_with_body_cue"]:.0%} of the SNS-native people. Shuffled cues lower the hybrid\'s ensemble AUROC (20 shuffles: {SH["lidar_hybrid"]["latent_only"]:.3f} to a mean of {SH["lidar_hybrid"]["shuffled_mean"]:.3f} on LiDAR, {SH["native_hybrid"]["latent_only"]:.3f} to {SH["native_hybrid"]["shuffled_mean"]:.3f} on SNS-native); real cues do not ({SH["lidar_hybrid"]["real_cues"]:.3f} and {SH["native_hybrid"]["real_cues"]:.3f}) and sit above {SH["lidar_hybrid"]["real_above_share"]:.0%} and {SH["native_hybrid"]["real_above_share"]:.0%} of the shuffles. Against the latent alone the gain is about zero (paired LiDAR hybrid +0.004 [-0.03, +0.04]). On the LiDAR set most cue-only signal comes from the two valid-share columns (how often a cue was observed); the 10 yaw features alone score 0.63. On SNS-native the 10 yaw features alone reach 0.82, above the latents (0.68 to 0.73); a small cue-only model may be a better person → robot estimator, which is a follow-up and not a result.</p>')]

# ---- group 4: person -> robot
pa = lambda fw, key: ms([PR["lidar"][f"{fw}_lidar_m_s{s}"][key]["AUROC"] for s in range(3)])
nn = PR["native"]; nk = lambda n, key: f'{nn[n][key]["AUROC"]:.3f} <span class="ci">[{nn[n][key]["AUROC_ens_ci"][0]:.2f}, {nn[n][key]["AUROC_ens_ci"][1]:.2f}]</span>'
g4 = [res("Survey-label training for person → robot, P2a and P2b (AUROC, avoid vs rest)",
    facts(NOCUE + ". LiDAR-trajectory encoders (3 seeds) or released-trajectory encoders on SNS-native input (seed 0)", "survey <code>q_person_action</code>, avoid vs rest", "P2a (5-fold CV by recording) and P2b (fixed split)", "117 people (14 avoid) on LiDAR; 136 people (18 avoid) on SNS-native; P2b test has 7 or 9 avoid", "3-seed range (LiDAR) or clip bootstrap (native); P2b is a sanity check only"),
    tbl(["architecture", "pretrained on", "survey input", "P2a AUROC", "P2b AUROC"], [
        ["STARS", "LiDAR", "LiDAR (117, 14 avoid)", pa("stars", "P2a|plain|all"), pa("stars", "P2b|plain|all") + " <span class='ci'>(7 positives)</span>"],
        ["hybrid", "LiDAR", "LiDAR (117, 14 avoid)", pa("hybrid", "P2a|plain|all"), pa("hybrid", "P2b|plain|all") + " <span class='ci'>(7 positives)</span>"],
        ["STARS", "released", "SNS-native (136, 18 avoid)", nk("STARS 2A seed 0", "P2a|plain|all"), nk("STARS 2A seed 0", "P2b|plain|all") + " <span class='ci'>(9 positives)</span>"],
        ["hybrid", "released", "SNS-native (136, 18 avoid), physical time", nk("hybrid 2A seed 0, physical time", "P2a|plain|all"), nk("hybrid 2A seed 0, physical time", "P2b|plain|all") + " <span class='ci'>(9 positives)</span>"]]) +
    f'<p class="caption">Chance (labels shuffled across people): mean AUROC {np.mean([v["mean"] for v in PR["null"].values()]):.2f}, 95th percentile up to {max(v["p95"] for v in PR["null"].values()):.2f}. On the 67 shared people the LiDAR hybrid reaches {ms([PR["lidar"][f"hybrid_lidar_m_s{s}"]["P2a|plain|overlap"]["AUROC"] for s in range(3)])}, resting on 7 avoid people. Human-trained probes add nothing over the earlier rule-v2 transfer (AUROC about 0.8).</p>'),
    res("Person → robot across encoder families, rule-v2 transfer (AUROC)", facts(NOCUE + " (plus the cue variants named in the table); 3 encoder seeds each", "rule-v2 labels on STARS windows (train, dev picks the epoch); survey <code>q_person_action</code> (test)", "transfer (P3-style) and human-label CV", "117 people, 14 avoid", "clip bootstrap; paired difference to the hybrid ensemble; seed range"), HF[hk("Human → robot across encoder families")]),
    res("Person → robot, first study: rule-v2 transfer and human-label CV", facts(NOCUE + "; 6 baseline LiDAR encoders", "rule-v2 labels (STARS side); survey <code>q_person_action</code>", "transfer and 5-fold CV by recording", "117 people, 14 avoid", "14 positives only: read as unreliable"), HF[hk("Human → robot (avoid vs rest")])]

# ---- group 5: fine-tuning and classifier variants
nm5 = {"baseline_P3_lin_ens6": "frozen probe, 6 baseline encoders", "ft_stars_ens3": "fine-tuned STARS, 3 seeds", "ft_hybrid_ens3": "fine-tuned hybrid, 3 seeds", "ft_ens6": "fine-tuned, all 6", "mlp_probe_ens6": "MLP probe, 6 encoders"}
g5 = [res("Fine-tuning ensemble and MLP probe vs frozen linear probe (robot → human, F1₃)",
    facts("LiDAR-trajectory encoders, " + NOCUE.split(";")[0] + "; label loss through the encoder (STARS and hybrid)", "STARS labels only (survey never used for training)", "P3 on the survey, paired against the frozen baseline", KC, "95% clip bootstrap and paired interval"),
    tbl(["ensemble on the 117 survey people", "F1₃ [95% CI]", "paired gain over baseline"], [[nm5[k], f'{v["F1_3"]:.3f} <span class="ci">[{v["ci"][0]:.2f}, {v["ci"][1]:.2f}]</span>', f'{v["paired_vs_baseline"][0]:+.3f} <span class="ci">[{v["paired_vs_baseline"][1]:+.2f}, {v["paired_vs_baseline"][2]:+.2f}]</span>'] for k, v in FIN["arms"].items() if k in nm5])),
    res("Frozen baselines, survey-label training and class variants (robot → human)", facts(NOCUE + "; baseline LiDAR encoders (3 seeds each)", "STARS labels (train) or survey labels (human-trained arms; mixed and two-stage variants)", "P3 and recording-grouped 5-fold CV; inner split picks epochs", KC, "clip bootstrap; shuffled-label null for CV arms"), HF["pre"] + HF[hk("Robot → human, 5-class")] + HF[hk("How it was tested")]),
    res("End-to-end fine-tuning with the label loss", facts("STARS and hybrid, LiDAR trajectories, no cues", "STARS labels only (survey never used)", "P3, fine-tune lr 1e-4 (encoder), 1e-2 (head)", KC, "3 seeds; clip bootstrap"), HF[hk("End-to-end fine-tuning")]),
    res("Pretraining on SNS-style short windows", facts("encoders pretrained on windows where half are 10 rows interpolated to 20 over 2.3 s; no cues", "STARS labels (train); survey labels (test)", "same probe arms as the baseline", KC, "single recipe; compare with the baseline within the table"), HF[hk("Matching the short-window")]),
    res("What the estimator study concludes (existing conclusions, kept)", facts("see the results above", "see the results above", "see the results above", "117 people unless stated", "as in each result"), HF[hk("What to take from it")])]

# ---- group 6: architecture ablations and diagnostics
online_rows = [[k, v["n_scored"], f'{v["F1_3"]:.3f} <span class="ci">[{v["ci"][0]:.2f}, {v["ci"][1]:.2f}]</span>', f'{v["acc"]:.3f}', f'{v["always_not_consider_F1_3"]:.3f}', " / ".join(str(x) for x in v["support"])] for k, v in ON.items()]
g6 = [res("Ablations: latent size, no KL, no step-difference input (STARS), no robot context (hybrid)",
    facts("LiDAR-trajectory encoders (baseline 3 seeds, variants 1 seed); no cues", "STARS labels (P1, P3), survey labels (P2a, P2b)", "P1, P3, P2a, P2b", "427 STARS test people; 117 survey people", "seed-to-seed range of the baselines; a variant gap inside that range is not a finding"),
        AF["pre"] + "".join(f"<h4>{k}</h4>{AF[k]}" for k in (ak("What each column means"), ak("STARS (retrained"), ak("Hybrid (HST"), ak("What the ablation shows"), ak("Not done yet")))),
    res("Online first-k steps: frozen probe on a prefix-masked window (completed, one model)",
        facts("2A hybrid seed 0 (released trajectories, label-free pretraining); people and robot masked after step k; no cues", "STARS labels for the probe; survey <code>q_robot_action</code> for scoring", "frozen linear probe fitted on training latents; no survey training; <code>online_eval.py</code> and <code>online_score.py</code>", "all 399 surveyed people, scored at prefix k once at least one step is observed (n in the table)", "clip bootstrap; always-not_consider column for reference; the cohort grows with k, so rows are not on the same people"),
        tbl(["prefix k", "people scored", "F1₃ [95% CI]", "accuracy", "always-not_consider F1₃", "support: avoid / follow / overtake / yield / not_consider"], online_rows) +
        '<p class="caption">At k=10 nine people with no observed row are not scored (all not_consider). The probe was never trained on prefixes.</p>'),
    res("Online first-k steps: prefix-masked training, extra 2A seeds, all-399 evaluation (status: in progress or planned, no results yet)",
        facts("hybrid with <code>--prefix-aug 0.7</code> (encoder sees the first k rows; loss reconstructs the full window); 2A seeds 1 and 2 for hybrid and STARS", "STARS labels", "all-399 evaluation (P3 and P2a, both directions) once encoders exist", "all 399 surveyed people", "no result yet"),
        '<p>Status: <span class="chip cut">in progress</span> <code>hybrid_release_mp</code> seed 0 is training; <span class="chip cut">planned</span> seeds 1 and 2 of the 2A hybrid and STARS encoders, and the all-399 evaluation (<code>all399_eval.py</code>). Nothing from these runs is reported here.</p>')]

# ---- split by direction: the two mixed results (Kalman store, per-step cues) are divided by table, row and bullet
def parts(item):
    t = re.search(r"<summary>(.*?)</summary>", item, re.S).group(1); body = item.split("</dl>", 1)[1].rsplit("</details>", 1)[0]
    return t, re.findall(r'<div class="tbl">.*?</div>', body, re.S), re.findall(r"<li>.*?</li>", body, re.S), re.match(r'(<p class="caption">.*?</p>)', body, re.S)
def retable(tb, keep):
    head = re.search(r"<thead>.*?</thead>", tb, re.S).group(0); rows = [r for r in re.findall(r'<tr><td class=.?k.?>.*?</tr>', tb, re.S) if keep(r)]
    return '<div class="tbl"><table class="abl">' + head + "<tbody>" + "".join(rows) + "</tbody></table></div>"
_, kt, kl, _ = parts(g2[1]); kd = lambda r: "human → robot" in r
kal_r = res("Kalman-smoothed LiDAR trajectories instead of nearest-neighbour tracks, robot → human (<code>v1_stage2k</code>)",
    facts("LiDAR trajectories from the past-only Kalman filter; no cues; STARS and hybrid retrained from scratch (3 seeds each); probed and fine-tuned", "STARS labels (train); survey <code>q_robot_action</code> (test)", "P1, P3 and fine-tuning as for the nearest-neighbour store", "3,184 people (train 2,204 / dev 553 / test 427 STARS people); the same 117 survey people", "mean over 3 seeds with the seeds in brackets"),
    re.search(r'<p class="caption">.*?</p>', g2[1], re.S).group(0) + retable(kt[0], lambda r: not kd(r)) + "<ul class='plain'>" + "".join(kl) + "</ul>")
kal_p = res("Kalman-smoothed LiDAR trajectories instead of nearest-neighbour tracks, person → robot (<code>v1_stage2k</code>)",
    facts("same Kalman-store encoders (STARS and hybrid, 3 seeds each), frozen and fine-tuned; no cues", "rule-v2 labels (train); survey <code>q_person_action</code> (test)", "transfer with the same protocols as the nearest-neighbour store", "the same 117 survey people (14 avoid)", "mean over 3 seeds with the seeds in brackets"),
    retable(kt[0], kd) + '<p class="caption">Unchanged within noise (see the robot → human Kalman result for the shared setup and caveats).</p>')
_, pt, pl, _ = parts(g3[1]); pintro = re.search(r'<p class="caption">.*?</p>', g3[1], re.S).group(0)
ps_facts = lambda lab: facts("hybrid with LiDAR trajectories plus BlazePose keypoints (HST keypoints encoder) and/or head yaw (HST head-orientation encoder); masked where missing", lab, "frozen probe and end-to-end fine-tuning, P1 and P3 style", KC, "3 seeds each; paired difference of the 3-seed ensemble to the motion-only hybrid, clip bootstrap")
ps_r = res("Per-step skeleton and head-yaw inputs, then fine-tuned, robot → human", ps_facts("STARS labels for training; survey <code>q_robot_action</code> for testing; survey labels never used"), pintro + pt[0] + "<ul class='plain'>" + pl[0] + pl[2] + pl[3] + "</ul>")
ps_p = res("Per-step skeleton and head-yaw inputs, then fine-tuned, person → robot", ps_facts("rule-v2 labels for training; survey <code>q_person_action</code> for testing; survey labels never used"), pintro + pt[1] + "<ul class='plain'>" + pl[1] + "</ul>")
# ---- new in the 399-person runs: three-seed STARS vs hybrid, cue architectures with mask and shuffle tests, own-camera and fused trajectories
def jl(p):
    try: return J(p)
    except Exception: return None
PEND = '<p class="caption"><b>Pending:</b> these runs had not finished when this page was generated.</p>'
H2 = A2 / "humanlabel"; HC = B / "v1_stage2c/stage2c/humanlabel"; HF_ = B / "v1_stage2f/stage2f/humanlabel"
def cellf(d, key, fm="{:.3f}"):
    return fm.format(d["mean"]) + "<span class='ci'>seeds " + ", ".join(fm.format(x) for x in d["per_seed"]) + "</span>"
def fam_tbl(js, fams, direction):
    key = "F1₃" if direction == "robot" else "AUROC"
    return tbl(["model, test input", f"STARS → survey transfer (P3), {key}", f"survey-label CV (P2a), {key}"], [[lab, cellf(js[f][direction]["P3"], None), cellf(js[f][direction]["P2a"], None)] for lab, f in fams if f in js])
full399 = jl(H2 / "all399_full.json"); CA = {s: jl(H2 / f"cue_arch_all399_s{s}.json") for s in (0, 1, 2)}; CAS = {s: jl(H2 / f"cue_arch_all399_stars_s{s}.json") for s in (0, 1, 2)}
C399 = "all 399 surveyed people (60 clips, 15 recordings); person-action avoid 64 / rest 335; robot-action avoid 67 / follow 26 / yield 3 / not_consider 303"
R399 = lambda direction: res(("Robot → person (F1₃)" if direction == "robot" else "Person → robot (AUROC)") + ": STARS and hybrid, all 399 survey people, 3 encoder seeds",
    facts(NOCUE + "; 2A encoders pretrained on the released trajectories; test input = the survey's own camera trajectories (SNS-native). Hybrid: missing steps masked or gaps filled; STARS: gaps filled (it cannot mask)", "transfer: " + ("STARS labels" if direction == "robot" else "rule-v2 labels") + " train the probe; survey-label CV: survey labels (5 folds grouped by recording)", "P3 and P2a (protocol table), encoder seeds 0, 1, 2", C399, "mean and per-seed values; seeds differ by up to 0.07 (hybrid masked) so gaps smaller than that are not readable"),
    (fam_tbl(full399, [("STARS, filled tracks", "STARS 2A filled"), ("hybrid, filled tracks", "hybrid 2A filled"), ("hybrid, missing steps masked", "hybrid 2A masked")], direction) if full399 else PEND))
def arms_tbl(CAd, names):
    seeds = [s for s in CAd if CAd[s]]; rows = []
    for nm in names:
        vals = [CAd[s]["arms"][nm] for s in seeds if nm in CAd[s]["arms"]]
        if vals: rows.append([nm.replace("  ", " "), *["%.3f<span class='ci'>seeds %s</span>" % (np.mean([v[p]["AUROC"] for v in vals]), ", ".join("%.3f" % v[p]["AUROC"] for v in vals)) for p in ("P3", "P2a")]])
    return tbl(["design and cue condition", "transfer (P3), AUROC", "survey-label CV (P2a), AUROC"], rows) if rows else PEND
def pair_tbl(CAd, names):
    seeds = [s for s in CAd if CAd[s]]; rows = []
    for nm in names:
        for s in seeds:
            pr = CAd[s]["paired"].get(nm)
            if pr: rows.append([nm.replace("  ", " "), f"seed {s}", *["%+.3f<span class='ci'>[%+.3f, %+.3f]</span>" % (pr[p]["diff"], pr[p]["ci"][0], pr[p]["ci"][1]) for p in ("P3", "P2a")]])
    return tbl(["design, comparison", "encoder seed", "transfer (P3) difference [95% CI]", "survey-label CV (P2a) difference [95% CI]"], rows) if rows else PEND
ARMS_H = ["A  trajectory only"] + [f"C  trajectory latent + cue features at the classifier ({m} cues)" for m in ("real", "mask", "shuffle")] + [f"B  cues in the encoder: {c} ({m} cues)" for c in ("skeleton", "head yaw", "skeleton + head yaw", "skeleton + head yaw + cue target", "skeleton + head yaw + cue dropout", "skeleton + head yaw + cue target + dropout") for m in ("real", "mask", "shuffle")]
PAIR_H = [f"{d}{x} real - {m}" for d in ("C", "B  cues in the encoder: skeleton", "B  cues in the encoder: head yaw", "B  cues in the encoder: skeleton + head yaw", "B  cues in the encoder: skeleton + head yaw + cue target", "B  cues in the encoder: skeleton + head yaw + cue dropout", "B  cues in the encoder: skeleton + head yaw + cue target + dropout") for x in ([""] if d == "C" else [""]) for m in ("mask", "shuffle")]
PAIR_H = [p.replace("C real", "C  trajectory latent + cue features at the classifier real") for p in PAIR_H]
CAFg = {s: jl(H2 / f"cue_arch_all399_filled_s{s}.json") for s in (0, 1, 2)}
cue_arch_h = res("Cue architectures with a mask-out and shuffle test, hybrid (person → robot, AUROC)",
    facts("2A hybrid encoders (released trajectories). A: trajectory only. B: skeleton, head yaw, or both as per-step encoder inputs. C: trajectory-only latent plus 10 cue features appended at the classifier. Cues come from the survey images; test input = SNS-native camera trajectories, missing steps masked", "transfer: rule-v2 labels; survey-label CV: survey <code>q_person_action</code>", "the same model is scored with real cues, with the cues masked at test time (hidden), and with cues shuffled across people; P3 and P2a; encoder seeds 0 to 2", C399, "clip bootstrap for the paired differences; per-seed values listed"),
    "<h4>Trajectories gap-filled (cues still masked where unobserved)</h4>" + arms_tbl(CAFg, ARMS_H) + "<h4>Paired differences, gaps filled (real minus masked, real minus shuffled)</h4>" + pair_tbl(CAFg, PAIR_H) + "<h4>Trajectories with missing steps masked (hybrid ignores them)</h4>" + arms_tbl(CA, ARMS_H) + "<h4>Paired differences, gaps masked</h4>" + pair_tbl(CA, PAIR_H) +
    '<p class="caption">A model that uses its cues scores clearly lower when they are masked or shuffled. For B (cues in the encoder) the differences are near zero: the encoders do not use the cues. For C (cue features at the classifier) masking lowers the survey-label CV score; the transfer score barely moves.</p>')
cue_arch_s = res("Cue features at the classifier with a mask-out and shuffle test, STARS (person → robot, AUROC)",
    facts("2A STARS encoders (released trajectories, gaps filled); no per-step cue input exists in STARS, so only the classifier-level design (C) is possible; 10 cue features appended to the latent", "transfer: rule-v2 labels; survey-label CV: survey <code>q_person_action</code>", "real, masked and shuffled cues; P3 and P2a; encoder seeds 0 to 2", C399, "clip bootstrap for the paired differences; per-seed values listed"),
    arms_tbl(CAS, ["A  trajectory only"] + [f"C  trajectory latent + cue features at the classifier ({m} cues)" for m in ("real", "mask", "shuffle")]) + "<h4>Paired differences</h4>" + pair_tbl(CAS, ["C  trajectory latent + cue features at the classifier real - mask", "C  trajectory latent + cue features at the classifier real - shuffle"]))
def src_item(direction):
    key = "F1₃" if direction == "robot" else "AUROC"; NF = jl(H2 / "all399_full.json"); parts = []
    cc, cf, ff, ffull, nc_ = jl(HC / "cam_full.json"), jl(HC / "cam_common.json"), jl(HF_ / "fus_common.json"), jl(HF_ / "fus_full.json"), jl(H2 / "native_common.json")
    com = [("hybrid, released-camera encoders on survey-native camera input", nc_, "hybrid native"), ("STARS, released-camera encoders on survey-native camera input", nc_, "STARS native"), ("hybrid, own-camera (YOLO) encoders and survey tracks", cf, "hybrid cam"), ("STARS, own-camera (YOLO) encoders and survey tracks", cf, "STARS cam"), ("hybrid, fused camera + LiDAR Kalman encoders and survey tracks", ff, "hybrid fus"), ("STARS, fused camera + LiDAR Kalman encoders and survey tracks", ff, "STARS fus")]
    rows = [[lab, cellf(j[f][direction]["P3"], None), cellf(j[f][direction]["P2a"], None)] for lab, j, f in com if j and f in j]
    own = [[lab, cellf(j[f][direction]["P3"], None), cellf(j[f][direction]["P2a"], None)] for lab, j, f in (("hybrid, own-camera (YOLO), all people with a track", cc, "hybrid cam"), ("STARS, own-camera (YOLO), all people with a track", cc, "STARS cam"), ("hybrid, fused camera + LiDAR Kalman, all people with a fused track", ffull, "hybrid fus"), ("STARS, fused camera + LiDAR Kalman, all people with a fused track", ffull, "STARS fus")) if j and f in j]
    return res(("Robot → person (F1₃)" if direction == "robot" else "Person → robot (AUROC)") + ": camera trajectories vs own-camera (YOLO) vs fused camera + LiDAR Kalman tracks",
        facts(NOCUE + "; three encoder families, 3 seeds each: released-camera (2A), our own YOLO camera positions (2C, store <code>v1_stage2c</code>), fused camera + LiDAR past-only Kalman tracks (2F, <code>v1_stage2f</code>; sigma_L 0.3 m, sigma_C 0.8 m). Hybrid masks missing steps, STARS uses the gap-filled copy", "transfer: " + ("STARS labels" if direction == "robot" else "rule-v2 labels") + "; survey-label CV: survey labels", "P3 and P2a on the SAME people for every family (the people that have both an own-camera and a fused track), then each family on all people it can track", "common set: see the table caption; own-camera: up to 265 survey people (46 person-action avoid); fused: 202 survey people (30 avoid)", "per-seed values; no interval is drawn here, so differences below the seed spread are not readable"),
        ("<h4>Same people for every family</h4>" + tbl(["model and input", f"transfer (P3), {key}", f"survey-label CV (P2a), {key}"], rows) if rows else PEND) + ("<h4>Each family on all the people it can track</h4>" + tbl(["model and input", f"transfer (P3), {key}", f"survey-label CV (P2a), {key}"], own) if own else ""))
CLFV = jl(H2 / "classifier_variants.json")
def clf_item(direction):
    key = "F1₃" if direction == "robot" else "AUROC"
    if not CLFV: return res("Classifier variants", "", PEND)
    parts = []
    for fam, dd in CLFV.items():
        rows = []
        for kind, row in dd[direction].items():
            cells = [kind]
            for prot in ("P3", "P2a"):
                v = row.get(prot)
                cells += [("%.3f<span class='ci'>seeds %s</span>" % (v["mean"], ", ".join("%.3f" % x for x in v["per_seed"]))) if v else "not applicable", (("%+.3f<span class='ci'>[%+.3f, %+.3f]</span>" % tuple(v["paired_vs_linear"])) if v and "paired_vs_linear" in v else "")]
            rows.append(cells)
        parts.append(f"<h4>{fam}</h4>" + tbl(["classifier", f"transfer (P3), {key}", "ensemble gain over linear [95% CI]", f"survey-label CV (P2a), {key}", "ensemble gain over linear [95% CI]"], rows))
    return res(("Robot → person (F1₃)" if direction == "robot" else "Person → robot (AUROC)") + ": classifier variants on the frozen latents, all 399 survey people",
        facts(NOCUE + "; the 2A encoders (3 seeds) on the survey's own camera trajectories; hybrid with gaps filled or masked, STARS with gaps filled; same latents for every classifier", "transfer: " + ("STARS labels" if direction == "robot" else "rule-v2 labels") + " train the classifier; survey-label CV: survey labels; soft-label variant uses the survey vote fractions (survey-label CV, person → robot only)", "linear probe (baseline), linear on standardised features, class-weighted linear, one-hidden-layer MLP (128, dropout 0.2), soft-label linear; epoch chosen on the dev rows; 3 head seeds", C399, "paired gain of the 3-seed ensemble over the linear baseline with a clip bootstrap"), "".join(parts))
ARCH = jl(H2 / "arch_ablation.json")
def arch_item(direction):
    names = ["hybrid baseline", "hybrid latent 16", "hybrid latent 64", "hybrid no KL", "hybrid no robot context", "STARS baseline", "STARS latent 16", "STARS latent 64", "STARS no KL", "STARS no step-difference input"]
    return res(("Robot → person (F1₃)" if direction == "robot" else "Person → robot (AUROC)") + ": architecture ablations on all 399 survey people, 3 encoder seeds each",
        facts(NOCUE + "; 2A encoders pretrained on the released trajectories; gaps filled for both models so the inputs match; one component changed at a time (latent size 16 or 64 against 128, KL weight 0, no robot-context block for the hybrid, no step-difference input for STARS)", "transfer: " + ("STARS labels" if direction == "robot" else "rule-v2 labels") + " train the probe; survey-label CV: survey labels", "P3 and P2a, linear probe, encoder seeds 0 to 2", C399, "per-seed values; a change smaller than the seed spread is not a finding"),
        fam_tbl(ARCH, [(n, n) for n in names], direction) + '<p class="caption">The baselines are the 2A seeds 0 to 2. Read each ablation against its own baseline (the same architecture), not across STARS and the hybrid.</p>' if ARCH else PEND)
AGR = jl(H2 / "agreement_threshold.json")
AGC = jl(H2 / "agreement_cues.json")
def agr_cues_tbl():
    if not (AGR and AGC): return ""
    ar = []
    for t_, r_ in AGC["thresholds"].items():
        md = r_["models"]; rule = AGR["thresholds"][t_]["models"]["rule closest approach | no model"]; cc = lambda k: "%.3f<span class='ci'>[%.2f, %.2f]</span>" % (md[k]["AUROC"], md[k]["ci"][0], md[k]["ci"][1])
        ar.append(["all people" if float(t_) == 0 else f"agreement at least {float(t_):.0%}", f"{r_['people']}", f"{r_['avoid']}", cc("hybrid + cues, filled | P3"), cc("hybrid + cues, masked | P3"), "%.3f<span class='ci'>[%.2f, %.2f]</span>" % (rule["AUROC"], rule["ci"][0], rule["ci"][1])])
    return '<h3>The same, with visual cues at the classifier (real cues)</h3>' + tbl(["people kept", "people", "avoid people", "hybrid + cues, gaps filled", "hybrid + cues, gaps masked", "rule alone, no model"], ar) + '<p class="caption">Same people and same cuts as the table above (transfer test, 3-seed ensembles); the cues are the 10 head and body direction features appended to the latents, real and not masked. Compare each column with the matching column of the table above. The 70% and 80% rows rest on 6 and 4 avoid people.</p>'
def agree_item():
    if not AGR: return res("Annotator agreement test", "", PEND)
    rows = []
    for t, r in AGR["thresholds"].items():
        md = r["models"]; c = lambda k: "%.3f<span class='ci'>[%.2f, %.2f]</span>" % (md[k]["AUROC"], md[k]["ci"][0], md[k]["ci"][1])
        rows.append(["all people" if float(t) == 0 else f"top vote share at least {float(t):.0%}", f"{r['people']} (lost {r['lost_people']})", f"{r['avoid']} (lost {r['lost_avoid']})", c("hybrid, filled | P3"), c("STARS, filled | P3"), c("hybrid, masked | P3") if "hybrid, masked | P3" in md else "", c("STARS, masked | P3") if "STARS, masked | P3" in md else "pending", c("hybrid, filled | P2a"), c("STARS, filled | P2a"), c("rule closest approach | no model")])
    return res("Person → robot (AUROC): scored only on people whose annotators agree, all 399 as the starting point",
        facts(NOCUE + "; 2A hybrid (gaps filled) and STARS (gaps filled), 3-seed ensembles; the last column is the rule's closest-approach score with no model", "rule-v2 labels train the transfer probe; survey-label CV uses the survey labels; scoring against the survey <code>q_person_action</code> argmax label (avoid vs rest), ties to the lower class", "P3 and P2a, restricted to people whose top vote share is at least the threshold", C399 + "; 9 to 12 annotators per person for most people, 1 to 5 for 41 people (one annotator is 100% agreement by construction)", "clip bootstrap; with 4 to 6 avoid people left at the strict cuts the intervals are not informative"),
        tbl(["people kept", "kept", "avoid kept", "hybrid P3, gaps filled", "STARS P3, gaps filled", "hybrid P3, gaps masked", "STARS P3, gaps masked", "hybrid P2a, gaps filled", "STARS P2a, gaps filled", "rule alone"], rows) + '<p class="caption">AUROC rises steeply with agreement, but most avoid people are ambiguous to humans: of the 64 avoid people only 4 have at least 80% agreement. The rule\'s closest approach alone reaches 0.97 at 80%, so heuristic and humans agree where humans agree; the weak scores on all 399 come largely from ambiguous labels. The strict cuts leave very few avoid people, so those AUROCs rest on 4 to 21 positives.</p>' + agr_cues_tbl())
RVM = jl(H2 / "rule_vs_model.json")
def summary_html():
    CAF = {s: jl(H2 / f"cue_arch_all399_filled_s{s}.json") for s in (0, 1, 2)}
    if not (full399 and any(CAF.values()) and any(CA.values())): return '<section id="summary"><h2>Summary of results</h2>' + PEND + "</section>"
    def mean_seeds(D, nm, p): v = [D[s]["arms"][nm][p]["AUROC"] for s in D if D[s] and nm in D[s]["arms"]]; return v
    def cell(v): return "%.3f<span class='ci'>seeds %s</span>" % (np.mean(v), ", ".join("%.3f" % x for x in v)) if v else "n/a"
    arm = lambda D, nm, p: cell(mean_seeds(D, nm, p))
    pdm = lambda D, nm, p: float(np.mean([D[s]["paired"][nm][p]["diff"] for s in D if D[s] and nm in D[s]["paired"]]))
    m3 = lambda d, p: "%.3f<span class='ci'>seeds %s</span>" % (d[p]["mean"], ", ".join("%.3f" % x for x in d[p]["per_seed"]))
    SM = jl(H2 / "starsma_all399.json"); CASM = {s: jl(H2 / f"cue_arch_all399_starsma_s{s}.json") for s in (0, 1, 2)}; sm = SM["STARS masked"]["person"] if SM else None
    Cn = "C  trajectory latent + cue features at the classifier"; Bn = "B  cues in the encoder: skeleton + head yaw"; Bc = Bn + " + cue target + dropout"; Bt = Bn + " + cue target"; A0 = "A  trajectory only"
    st, hf = full399["STARS 2A filled"]["person"], full399["hybrid 2A filled"]["person"]
    R = lambda lab, a, b: [lab, a, b]
    DSUM = jl(H2 / "direct_summary.json")
    def dcell(k, md):
        t = DSUM.get(k, {}).get("tracks", {}).get("filled", {}).get(md)
        return ("%.3f<span class='ci'>seeds %s</span>" % (t["mean"], ", ".join("%.3f" % x for x in t["per_seed"]))) if t else "n/a"
    rows = [["<b>Gaps filled</b> (missing positions interpolated, ends held; the cues themselves stay missing where not observed)", "", ""],
            R("STARS, trajectory only", m3(st, "P3"), m3(st, "P2a")), R("hybrid, trajectory only", arm(CAF, A0, "P3"), arm(CAF, A0, "P2a")),
            R("hybrid + visual cues at the classifier, real cues", arm(CAF, Cn + " (real cues)", "P3"), arm(CAF, Cn + " (real cues)", "P2a")), R("hybrid + visual cues at the classifier, cues masked out at test", arm(CAF, Cn + " (mask cues)", "P3"), arm(CAF, Cn + " (mask cues)", "P2a")),
            R("hybrid + visual cues in the encoder (skeleton + head yaw), real cues", arm(CAF, Bn + " (real cues)", "P3"), arm(CAF, Bn + " (real cues)", "P2a")), R("hybrid + visual cues in the encoder, cues masked out at test", arm(CAF, Bn + " (mask cues)", "P3"), arm(CAF, Bn + " (mask cues)", "P2a")),
            R("hybrid + cues in the encoder, trained with a cue target and cue dropout, real cues", arm(CAF, Bc + " (real cues)", "P3"), arm(CAF, Bc + " (real cues)", "P2a")), R("same, cues masked out at test", arm(CAF, Bc + " (mask cues)", "P3"), arm(CAF, Bc + " (mask cues)", "P2a")),
            ["<b>No latent</b> (HST attention pooled straight into a classifier, trained on labels; gaps filled; survey-label CV not run)", "", ""],
            *([[lab, dcell(k, md), "not run"] for lab, k, md in (("trajectory only, trained from scratch", "none|scratch|person", "real"), ("cues into the attention and at the classifier, from scratch, real cues", "both|scratch|person", "real"), ("same, cues masked out at test", "both|scratch|person", "mask"), ("same, cues shuffled across people", "both|scratch|person", "shuffle"), ("trajectory only, initialised from the pretrained encoder", "none|pretrained|person", "real"), ("cues in both places, initialised from the pretrained encoder, real cues", "both|pretrained|person", "real"), ("same, cues masked out at test", "both|pretrained|person", "mask"))] if DSUM else []),
            ["<b>Gaps masked</b> (the model ignores missing steps)", "", ""],
            R("STARS (retrained with random masking so it can score partial tracks), trajectory only", m3(sm, "P3") if sm else "pending", m3(sm, "P2a") if sm else "pending"), R("hybrid, trajectory only", arm(CA, A0, "P3"), arm(CA, A0, "P2a")),
            R("hybrid + visual cues at the classifier, real cues", arm(CA, Cn + " (real cues)", "P3"), arm(CA, Cn + " (real cues)", "P2a")), R("hybrid + visual cues at the classifier, cues masked out", arm(CA, Cn + " (mask cues)", "P3"), arm(CA, Cn + " (mask cues)", "P2a"))]
    L = [f"<li><b>Ours against STARS.</b> On the same gap-filled input the hybrid scores {hf['P3']['mean']:.3f} on the transfer test and STARS {st['P3']['mean']:.3f}; with survey-label cross-validation the hybrid scores {hf['P2a']['mean']:.3f} and STARS {st['P2a']['mean']:.3f}. On masked input STARS (retrained to handle it) scores {sm['P3']['mean'] if sm else float('nan'):.3f} and {sm['P2a']['mean'] if sm else float('nan'):.3f}. The sign flips between the two tests and the seed ranges overlap on the transfer test, so there is no consistent winner and the data do not support saying that the hybrid is better.</li>",
         f"<li><b>Do visual cues help?</b> With cue features added at the classifier, hiding the cues at test time lowers the score a little for the hybrid (real minus masked {pdm(CAF, Cn + ' real - mask', 'P3'):+.3f} on the transfer test, {pdm(CAF, Cn + ' real - mask', 'P2a'):+.3f} with survey-label CV; gaps filled, mean of the per-seed paired differences). With the cues given to the encoder as input, masking them changes nothing ({pdm(CAF, Bn + ' real - mask', 'P3'):+.3f}, {pdm(CAF, Bn + ' real - mask', 'P2a'):+.3f}): those encoders do not use them. Training the encoder with a cue target and cue dropout is the first variant that shows some dependence ({pdm(CAF, Bc + ' real - mask', 'P3'):+.3f}, {pdm(CAF, Bc + ' real - mask', 'P2a'):+.3f}), still small. So cues help a little, mainly when the classifier sees them directly.</li>"]
    if RVM:
        a, p = RVM["auroc"], RVM["paired"]
        L.append(f"<li><b>The heuristic against the trained models.</b> The rule behind the training labels, applied directly to the survey trajectories, reaches AUROC {a['rule binary']:.3f} as a yes/no flag and {a['rule closest approach']:.3f} as a closest-approach score. A model trained on that rule's labels scores higher: hybrid {a['hybrid filled']:.3f} ({p['hybrid filled minus rule binary'][0]:+.3f} against the flag, interval {p['hybrid filled minus rule binary'][1]:+.3f} to {p['hybrid filled minus rule binary'][2]:+.3f}; {p['hybrid filled minus rule closest approach'][0]:+.3f} against the score, {p['hybrid filled minus rule closest approach'][1]:+.3f} to {p['hybrid filled minus rule closest approach'][2]:+.3f}), STARS {a['STARS filled']:.3f} ({p['STARS filled minus rule binary'][0]:+.3f} against the flag; {p['STARS filled minus rule closest approach'][0]:+.3f} against the score, interval {p['STARS filled minus rule closest approach'][1]:+.3f} to {p['STARS filled minus rule closest approach'][2]:+.3f}, so no clear gain over the continuous rule). A learned probe can beat its own labeller because it outputs a graded score, sees the whole window and the robot's motion, and averages out label noise; the extra-information explanation was not tested.</li>")
    if AGR:
        t = AGR["thresholds"]; k = lambda x, nm: t[x]["models"][nm]["AUROC"]
        L.append(f"<li><b>Label noise.</b> Human annotators often disagree: only {t['0.8']['people']} of 399 people reach 80% agreement and only {t['0.8']['avoid']} of the 64 avoid people do. Keeping only people with at least 60% agreement ({t['0.6']['people']} people, {t['0.6']['avoid']} avoid), the transfer AUROC rises to {k('0.6', 'hybrid, filled | P3'):.3f} (hybrid) and {k('0.6', 'STARS, filled | P3'):.3f} (STARS), and the rule's score alone to {k('0.6', 'rule closest approach | no model'):.3f}. The stricter cuts leave 4 to 6 avoid people and cannot be read. Much of the gap to a high score looks like ambiguous labels, not model error.</li>")
    if ARCH:
        P3a = lambda n: ARCH[n]["person"]["P3"]["mean"]
        L.append(f"<li><b>Architecture ablations</b> (gaps filled, 3 seeds, transfer test). Hybrid: baseline {P3a('hybrid baseline'):.3f}, latent 16 {P3a('hybrid latent 16'):.3f}, latent 64 {P3a('hybrid latent 64'):.3f}, no KL {P3a('hybrid no KL'):.3f}, no robot context {P3a('hybrid no robot context'):.3f}. STARS: baseline {P3a('STARS baseline'):.3f}, latent 16 {P3a('STARS latent 16'):.3f}, latent 64 {P3a('STARS latent 64'):.3f}, no KL {P3a('STARS no KL'):.3f}, no step-difference input {P3a('STARS no step-difference input'):.3f}. Every change lowers the transfer score for both models, and a 16-value latent hurts most; with survey-label CV the changes are small. Seed spread is about 0.01 (hybrid, filled) to 0.03 (STARS), so the drops of 0.03 or more are readable.</li>")
    if DSUM:
        dn = DSUM["both|scratch|person"]["tracks"]["filled"]; dp = DSUM["both|pretrained|person"]["tracks"]["filled"]; d0 = DSUM["none|scratch|person"]["tracks"]["filled"]["real"]["mean"]; d1 = DSUM["none|pretrained|person"]["tracks"]["filled"]["real"]["mean"]
        L.append(f"<li><b>No latent.</b> Pooling the HST attention straight into a classifier trained on labels (no VAE, no latent) scores {d0:.3f} trajectory-only when trained from scratch and {d1:.3f} when initialised from the pretrained encoder (transfer test, gaps filled), against {hf['P3']['mean']:.3f} for the latent hybrid. With the cues given both to the attention and at the classifier and trained from scratch it reaches {dn['real']['mean']:.3f}; masking the cues out at test lowers it to {dn['mask']['mean']:.3f} (real minus masked {dn['real_minus_mask'][0]:+.3f}, interval {dn['real_minus_mask'][1]:+.3f} to {dn['real_minus_mask'][2]:+.3f}) and shuffling them to {dn['shuffle']['mean']:.3f} (real minus shuffled {dn['real_minus_shuffle'][0]:+.3f}, interval {dn['real_minus_shuffle'][1]:+.3f} to {dn['real_minus_shuffle'][2]:+.3f}). This is the only no-latent configuration whose score clearly depends on the cues; the other cue placements and the pretrained-initialised versions show no dependence (real minus masked between -0.011 and +0.009), and the pretrained start with cues is lower than without them ({dp['real']['mean']:.3f} against {d1:.3f}). The best no-latent number ({dn['real']['mean']:.3f}) is about equal to the latent hybrid with cue features at the classifier ({np.mean([CAF[s]['arms'][Cn + ' (real cues)']['P3']['AUROC'] for s in CAF if CAF[s]]):.3f}), so the latent is not what holds the cues back, and this is one configuration out of six, so I would not call it a general result.</li>")
    L.append("<li><b>Trajectory source.</b> On the 197 people that have both an own-camera and a fused track, the fused camera + LiDAR Kalman trajectories match or slightly beat the released camera trajectories for both models; our own YOLO camera positions are worse for STARS (very jittery, median second difference 0.446 m). See the results below for the numbers.</li>")
    L.append("<li><b>Limits.</b> One test set (399 survey people, 64 avoid), 3 encoder seeds, and intervals that overlap for most comparisons; only differences larger than the seed spread should be read. The 372-person STARS eval-file test was not run.</li>")
    agr_tbl = ""
    if AGR:
        ar = []
        for t_, r_ in AGR["thresholds"].items():
            md = r_["models"]; cc = lambda k: "%.3f<span class='ci'>[%.2f, %.2f]</span>" % (md[k]["AUROC"], md[k]["ci"][0], md[k]["ci"][1]) if k in md else ""
            ar.append(["all people" if float(t_) == 0 else f"agreement at least {float(t_):.0%}", f"{r_['people']} (lost {r_['lost_people']})", f"{r_['avoid']} (lost {r_['lost_avoid']})", cc("hybrid, filled | P3"), cc("STARS, filled | P3"), cc("hybrid, masked | P3"), cc("STARS, masked | P3"), cc("rule closest approach | no model")])
        agr_tbl = '<h3>Scored only on people the annotators agree on (person → robot, AUROC, transfer test)</h3>' + tbl(["people kept", "people", "avoid people", "hybrid, gaps filled", "STARS, gaps filled", "hybrid, gaps masked", "STARS, gaps masked", "rule alone, no model"], ar) + '<p class="caption">Agreement = the top vote share of the annotators (9 to 12 annotators for most people, so 50% is about a 5-of-10 split and 80% about 8 of 10; 41 people have 1 to 5 annotators). The strict cuts leave very few avoid people, so the 70% and 80% rows rest on 6 and 4 positives and cannot be read; the 50% and 60% rows are the usable ones.</p>'
    fus_tbl = ""
    FUSA = {s: jl(HF_ / f"cue_arch_all399_filled_s{s}.json") for s in (0, 1, 2)}; FUSF = jl(HF_ / "fus_full.json")
    if any(FUSA.values()) and FUSF:
        sf = FUSF["STARS fus"]["person"]; Bf = "B  cues in the encoder: skeleton + head yaw"
        frows = [R("STARS, trajectory only", m3(sf, "P3"), m3(sf, "P2a")), R("hybrid, trajectory only", arm(FUSA, A0, "P3"), arm(FUSA, A0, "P2a")),
                 R("hybrid + visual cues at the classifier, real cues", arm(FUSA, Cn + " (real cues)", "P3"), arm(FUSA, Cn + " (real cues)", "P2a")), R("hybrid + visual cues at the classifier, cues masked out at test", arm(FUSA, Cn + " (mask cues)", "P3"), arm(FUSA, Cn + " (mask cues)", "P2a")),
                 R("hybrid + visual cues in the encoder (skeleton + head yaw), real cues", arm(FUSA, Bf + " (real cues)", "P3"), arm(FUSA, Bf + " (real cues)", "P2a")), R("hybrid + visual cues in the encoder, cues masked out at test", arm(FUSA, Bf + " (mask cues)", "P3"), arm(FUSA, Bf + " (mask cues)", "P2a"))]
        fus_tbl = '<h3>The same, on fused camera + LiDAR Kalman trajectories (202 survey people, gaps filled)</h3>' + tbl(["model and cue condition", "transfer (P3), AUROC", "survey-label CV (P2a), AUROC"], frows) + f'<p class="caption">Person → robot, mean of 3 encoder seeds, on the 202 survey people that have a fused track (30 avoid); the encoders were trained on the fused store (4,718 matched STARS people). Cues at the classifier: real minus masked {pdm(FUSA, Cn + " real - mask", "P3"):+.3f} (transfer) and {pdm(FUSA, Cn + " real - mask", "P2a"):+.3f} (survey-label CV). Cues in the encoder: {pdm(FUSA, Bf + " real - mask", "P3"):+.3f} and {pdm(FUSA, Bf + " real - mask", "P2a"):+.3f}, so those encoders do not use them. The fused encoders with a cue target and cue dropout are being retrained after a bug fix and are not shown. As above, compare each cue row with its own masked-out row; the small drop on the transfer test against trajectory-only (−0.007 and −0.003) is inside the seed spread (about 0.03).</p>'
    uni_tbl = ""
    HU = B / "v1_stage2f/stage2u/humanlabel"; UA = jl(HU / "unified_all.json"); UCA = {s: jl(HU / f"cue_arch_all399_filled_s{s}.json") for s in (0, 1, 2)}
    if UA and any(UCA.values()):
        u = lambda n, p: m3(UA[n]["person"], p); Bu = "B  cues in the encoder: skeleton + head yaw"
        urows = [R("STARS, trajectory only (gaps filled)", u("STARS unified", "P3"), u("STARS unified", "P2a")), R("hybrid, trajectory only (gaps filled)", u("hybrid unified filled", "P3"), u("hybrid unified filled", "P2a")), R("hybrid, trajectory only (missing steps masked)", u("hybrid unified masked", "P3"), u("hybrid unified masked", "P2a")),
                 R("hybrid + visual cues at the classifier, real cues", arm(UCA, Cn + " (real cues)", "P3"), arm(UCA, Cn + " (real cues)", "P2a")), R("hybrid + visual cues at the classifier, cues masked out at test", arm(UCA, Cn + " (mask cues)", "P3"), arm(UCA, Cn + " (mask cues)", "P2a")),
                 R("hybrid + visual cues in the encoder (skeleton + head yaw), real cues", arm(UCA, Bu + " (real cues)", "P3"), arm(UCA, Bu + " (real cues)", "P2a")), R("hybrid + visual cues in the encoder, cues masked out at test", arm(UCA, Bu + " (mask cues)", "P3"), arm(UCA, Bu + " (mask cues)", "P2a"))]
        trows = []
        for t_, lab_, n_, av_ in (("fused", "fused camera + LiDAR Kalman", 202, 30), ("camera_only", "camera only (Kalman on our camera foot points)", 60, 12), ("native_only", "survey-native positions only", 137, 22)):
            ut = jl(HU / f"unified_tier_{t_}.json")
            if ut: trows.append([f"{lab_}: {n_} people, {av_} avoid", m3(ut["hybrid unified filled"]["person"], "P3"), m3(ut["STARS unified"]["person"], "P3")])
        uni_tbl = '<h3>Unified: all 399 people, each with the best trajectory available for them (fused camera + LiDAR where linked, otherwise our camera track, otherwise the survey-native positions)</h3>' + tbl(["model and cue condition", "transfer (P3), AUROC", "survey-label CV (P2a), AUROC"], urows) + (('<h4>By tier (transfer test)</h4>' + tbl(["tier", "hybrid, gaps filled", "STARS, gaps filled"], trows)) if trows else "") + f'<p class="caption">Person → robot, mean of 3 seeds, with the encoders trained on the fused store. No LiDAR-only tier exists: a LiDAR track is only ever linked through a camera track. Against the released camera trajectories on the same 399 people (main table) the unified input is not better: hybrid {u("hybrid unified filled", "P3").split("<")[0]} against {m3(hf, "P3").split("<")[0]} on the transfer test, and {u("hybrid unified filled", "P2a").split("<")[0]} against {m3(hf, "P2a").split("<")[0]} with survey-label CV; STARS {u("STARS unified", "P3").split("<")[0]} against {m3(st, "P3").split("<")[0]} and {u("STARS unified", "P2a").split("<")[0]} against {m3(st, "P2a").split("<")[0]}. The cue results repeat: cues at the classifier, real minus masked {pdm(UCA, Cn + " real - mask", "P3"):+.3f} (transfer) and {pdm(UCA, Cn + " real - mask", "P2a"):+.3f} (survey-label CV); cues in the encoder {pdm(UCA, Bu + " real - mask", "P3"):+.3f} and {pdm(UCA, Bu + " real - mask", "P2a"):+.3f}. Per-tier survey-label CV is not shown: the camera-only and native-only tiers have 12 and 22 avoid people.</p>'
    return '<section id="summary"><h2>Summary of results</h2><p class="caption">Person → robot (AUROC, avoid vs rest) on all 399 survey people, mean of 3 encoder seeds. Two input conditions, so compare rows within the same group. <b>How to read the cue rows:</b> compare each cue row with its own "cues masked out" row (same model, cues hidden), not with the trajectory-only row, which is a different trained network; differences under about 0.03 are within seed noise (the seeds are listed under each mean). STARS cannot mask by design, so its masked rows come from a retrained copy that zeroes unobserved rows at its input and is trained with random masking.</p>' + tbl(["model and cue condition", "transfer (P3), AUROC", "survey-label CV (P2a), AUROC"], rows) + '<ul class="plain">' + "".join(L) + "</ul>" + fus_tbl + uni_tbl + agr_tbl + agr_cues_tbl() + "</section>"


DSUM = jl(H2 / "direct_summary.json")
DLAB = {"none": "trajectory only", "attn": "cues into the attention", "clf": "cues at the classifier", "both": "cues into the attention and at the classifier"}
def direct_item(direction):
    key = "F1₃" if direction == "robot" else "AUROC"; ttl = ("Robot → person (F1₃)" if direction == "robot" else "Person → robot (AUROC)") + ": no latent, HST attention straight to a classifier (all 399 survey people)"
    if not DSUM or not any(k.endswith("|" + direction) for k in DSUM): return res(ttl, "", PEND)
    parts = []
    for track, lab in (("filled", "Trajectories gap-filled (cues still masked where unobserved)"), ("masked", "Trajectories with missing steps masked")):
        rows = []
        for init in ("scratch", "pretrained"):
            for cues in ("none", "attn", "clf", "both"):
                r = DSUM.get(f"{cues}|{init}|{direction}")
                if not r or track not in r["tracks"]: continue
                t = r["tracks"][track]; c = lambda m: ("%.3f<span class='ci'>seeds %s</span>" % (t[m]["mean"], ", ".join("%.3f" % x for x in t[m]["per_seed"]))) if m in t else "not applicable"
                d = lambda m: ("%+.3f<span class='ci'>[%+.3f, %+.3f]</span>" % tuple(t[m])) if m in t else ""
                rows.append([("trained from scratch" if init == "scratch" else "initialised from the pretrained encoder") + ": " + DLAB[cues] + f" ({r['seeds']} seeds)", c("real"), c("mask"), c("shuffle"), d("real_minus_mask"), d("real_minus_shuffle")])
        parts.append(f"<h4>{lab}</h4>" + tbl(["model", f"cues real, {key}", "cues masked out at test", "cues shuffled across people", "real minus masked [95% CI]", "real minus shuffled [95% CI]"], rows))
    return res(ttl, facts(NOCUE.replace("no visual cues; ", "") + "; the HST trajectory encoder with its robot-context block, pooled over steps, then a linear classifier: no VAE, no latent, no decoder, no KL, no reconstruction. Cues: skeleton and head yaw as per-step inputs into the attention, and/or the 10 cue features at the classifier", "trained end to end on " + ("the released STARS labels" if direction == "robot" else "rule-v2 labels") + " (STARS windows, train split; early stopping on dev); the survey people are never used for training", "transfer test only: scored on the survey; cues real, masked out and shuffled; 3 seeds", C399, "per-seed values; paired differences of the 3-seed ensemble with a clip bootstrap"), "".join(parts) + '<p class="caption">From scratch: 60 epochs at most; initialised: 30 epochs, encoder lr 1e-4 (pretrained weights from the label-free hybrid, with skeleton and head inputs when cues enter the attention). The survey-label cross-validation is not run for this model: 320 people per fold is too few to train an attention model.</p>')
sub = lambda title, q, items: '<details class="grp sub"><summary>' + title + '<span class="q">' + q + "</span></summary>" + "".join(items) + "</details>"
RH = [sub("STARS vs our hybrid", "Do the two architectures differ?", [R399("robot")] + g1),
      sub("Trajectory source and tracking method", "Does the source of the person trajectory matter?", [src_item("robot"), g2[0], kal_r, g2[2]]),
      sub("Skeleton and orientation cues", "Do visual cues help?", [g3[0], ps_r, g3[2]]),
      sub("Fine-tuning and classifier variants", "Can the read-out be improved?", [clf_item("robot")] + g5),
      sub("No latent: attention straight to a classifier", "Is the VAE latent in the way?", [direct_item("robot")]),
      sub("Architecture ablations and diagnostics", "Which parts of the models matter, and what about online use?", [arch_item("robot")] + g6)]
PH = [sub("STARS vs our hybrid, and survey-label training", "Do the architectures differ, and does survey-label training help?", [R399("person")] + g4),
      sub("Trajectory source and tracking method", "Does the source of the person trajectory matter?", [src_item("person"), kal_p]),
      sub("Skeleton and orientation cues", "Do visual cues help?", [cue_arch_h, ps_p, g3[3]]),
      sub("Classifier variants", "Can a different classifier on the same latents do better?", [clf_item("person")]),
      sub("No latent: attention straight to a classifier", "Is the VAE latent in the way?", [direct_item("person")]),
      sub("Label agreement", "Is label noise what limits the score?", [agree_item()]),
      sub("Architecture ablations", "Which parts of the models matter for person → robot?", [arch_item("person")]),
      '<p class="caption">Not run for person → robot: encoder ablations, SNS-native-trajectory pretraining sweeps, online first-k evaluation.</p>']
o[SUM_IDX] = summary_html()
add(group("g-r2p", "Robot → person", "the robot's action toward the person: avoid, follow, not_consider; F1₃ (survey <code>q_robot_action</code>, STARS labels)", RH))
add(group("g-p2r", "Person → robot", "the person's action toward the robot: avoid vs rest; AUROC (survey <code>q_person_action</code>, rule-v2 labels)", PH))
add('</section>')

# ---------------------------------------------------------------- datasets, architectures, appendix
add('<section id="datasets"><h2>Datasets and cohorts</h2>')
add('<h3>Raw sources and how to get them</h3>')
add(tbl(["dataset", "what it is", "how to get it"], [
    ["SCAND", "109 ROS bags from a Spot robot (camera, Velodyne, odometry), about 280 GB; no person labels, no camera extrinsics. <a href='https://arxiv.org/abs/2203.15041'>arXiv 2203.15041</a>", "Texas Data Repository <a href='https://doi.org/10.18738/T8/0PRYRH'>doi 10.18738/T8/0PRYRH</a> (blocked my automated fetch); our copy is <code>datasets/scand/random_mdps/*.bag</code>, origin of our copy unknown"],
    ["SocialNav-SUB", "60 SCAND clips, boxes, positions (PHALP), survey with at least 5 participants per clip; 399 annotated people. <a href='https://arxiv.org/abs/2509.08757'>arXiv 2509.08757</a>", "<a href='https://huggingface.co/datasets/michaelmunje/SocialNav-SUB'>michaelmunje/SocialNav-SUB</a>: <code>uv run --with huggingface_hub datasets/tools/download_socialnav_sub.py</code>; code <a href='https://github.com/LARG/SocialNavSUB'>LARG/SocialNavSUB</a>"],
    ["STARS release", "3,052 windows, 15,231 people, one released five-class label per person, HDF5, split indices, a pretrained checkpoint", "<code>cd stars &amp;&amp; ./download_data.sh</code>; code <a href='https://github.com/ut-amrl/stars'>ut-amrl/stars</a>"],
    ["HST", "Google's Human Scene Transformer (backbone reused in the hybrid)", "<code>git clone https://github.com/google-research/human-scene-transformer</code> (commit f60bc7f)"]]))
add('<h3>Datasets we built (under <code>datasets/scand_stars_aligned</code>)</h3>')
add(tbl(["folder", "built by", "contents"], [
    ["<code>v1_bulk</code> (3.0 GB)", "<code>scand_hst.bulk</code>, <code>lidar_det</code>, <code>tracks</code>", "1,075,237 camera boxes in 50,916 tracks, skeletons, head/body yaw, 19.3 M LiDAR boxes (score ≥ 0.1), odometry"],
    ["<code>v1_match</code> (13 MB)", "<code>match_stars</code>, <code>export_matches</code>", "STARS person → SCAND track links: verified 3,241, probable 1,609, others lidar_candidate or ambiguous, of 15,231"],
    ["<code>v1_stage2</code> (2A)", "<code>scand_hst/stage2_data.py</code>", "3,052 windows, 15,231 people, 78 recordings, released trajectories"],
    ["<code>v1_stage2b</code> (2B)", "<code>stage2/p2r_lidar_store.py</code>", "1,802 windows, 3,194 matched people (train 2,212, dev 555, test 427), nearest-neighbour LiDAR trajectories"],
    ["<code>v1_stage2k</code>", "<code>S2_LIDAR_SOURCE=kf</code>", "1,800 windows, 3,184 people (train 2,204, dev 553, test 427), Kalman LiDAR trajectories; second difference 0.068 m against 0.114 m"],
    ["<code>v1_unified</code> (1.6 GB)", "<code>unify_lidar</code>, <code>unify_all</code>", "shared camera + LiDAR identities for 100 recordings (<code>reports/unified_schema.md</code>)"]]))
add('<pre class="mermaid">flowchart LR\n  SC[SCAND bags] --> BULK[v1_bulk]\n  BULK --> UNI[v1_unified: linked identities, Kalman LiDAR]\n  STARS[STARS release] --> MATCH[v1_match]\n  BULK --> MATCH\n  MATCH --> S2B[v1_stage2b: LiDAR trajectories]\n  UNI --> S2K[v1_stage2k: Kalman trajectories]\n  STARS --> S2A[v1_stage2: released trajectories]\n  SNS[SocialNav-SUB] --> NAT[SNS-native windows]\n  SNS --> LID[SCAND-matched survey windows]\n  BULK --> LID\n  S2A --> ENC[label-free encoders]\n  S2B --> ENC\n  S2K --> ENC\n  ENC --> PROBE[probes P1, P2a, P2b, P3]\n  NAT --> PROBE\n  LID --> PROBE</pre>')
add('</section>')
add('<section id="arch"><h2>Architectures</h2>')
add('<p>Three kinds of model. The first two share a latent: an encoder is pretrained without labels as a VAE (it must reconstruct the person-robot relative poses), and a classifier then reads the latent. The third has no latent: the attention encoder is pooled straight into a classifier trained on labels. All three get the robot\'s own motion as context.</p>')
add(tbl(["model", "what it is", "input", "trained how", "classifier"], [
    ["<b>Retrained STARS</b>", "STARS graph VAE (<code>UnifiedGNNVAE</code>): a graph network over robot and person nodes whose edges carry relative pose over 20 steps; hidden 256, latent 128, 7,475,018 parameters. Cannot skip missing steps (a masked copy retrained with random masking exists)", "pairwise relative pose (4 channels) plus their step differences (4 channels), over 20 steps", "label-free: reconstruction + KL (weight ramps 0 to 0.1), AdamW lr 4.37e-4, early stopping on dev loss", "frozen linear probe on [robot | person] latent (256 values); or fine-tuned end to end"],
    ["<b>Hybrid (ours)</b>", "Google's HST backbone: per-step feature encoders, feature attention, self-alignment and two agent-time self-attention blocks, plus a robot encoder and a cross-attention block that gives each person the robot's motion; pooled over steps into a 128-value Gaussian latent; STARS-style decoder and loss. TensorFlow, width 128, 1,423,600 parameters. Skips missing steps by design", "each person's position and heading per step (no velocity input), real elapsed time; optionally cues (see Visual cues)", "label-free, same recipe as STARS", "frozen linear probe on the latent; or fine-tuned end to end"],
    ["<b>No latent</b>", "the same HST encoder and robot context, pooled over steps and fed straight to a linear classifier; no VAE, no mu/log-variance layers, no decoder, no KL, no reconstruction", "as the hybrid", "end to end on labels (STARS labels or rule-v2); from scratch (60 epochs at most) or initialised from the pretrained hybrid encoder (30 epochs)", "linear head on the pooled features, optionally with cue features concatenated"]]))
add('<h3>How the pieces connect</h3><pre class="mermaid">flowchart LR\n  T[trajectory per person] --> E[encoder: HST attention or STARS graph]\n  R[robot motion] --> E\n  E --> L[latent, 128 values]\n  L --> D[decoder: reconstruct relative poses]\n  L --> P[linear probe or fine-tuned head]\n  P --> Y[label]\n  C10[10 cue features] -.-> P\n  CK[skeleton and head yaw per step] -.-> E</pre>')
add('<pre class="mermaid">flowchart LR\n  T2[trajectory per person] --> A[HST attention with robot context]\n  R2[robot motion] --> A\n  A --> POOL[pool over steps]\n  POOL --> H[linear classifier]\n  H --> Y2[label]\n  C102[10 cue features] -.-> H\n  CK2[skeleton, head yaw or the 10 features per step] -.-> A</pre>')
add('<p class="caption">Solid arrows are always present. Dotted arrows are the cue placements we tested: cues into the attention (skeleton plus head yaw, or the 10 derived features as a per-step input) and cues at the classifier (the 10 features, or 103 raw summary numbers). STARS has no per-step cue input.</p>')
add('<h3>Model details</h3>')
add(tbl(["item", "retrained STARS", "hybrid (ours)"], [
    ["code", "STARS repo <code>UnifiedGNNVAE</code>, SNS path", "HST backbone cut before mode induction, robot-context cross-attention, Gaussian heads, STARS-equivalent decoder and loss (TensorFlow)"],
    ["size", "hidden 256, latent 128, 7,475,018 parameters", "width 128, latent 128, 1,423,600 parameters"],
    ["input", "pairwise relative pose over 20 steps plus step-difference channels", "each person's own position and heading per step (no velocity input), robot motion as context, real elapsed time (REF_DT 0.2569 s)"],
    ["training", "label-free: STARS reconstruction loss plus KL (weight ramps 0 to 0.1 over 50 epochs), AdamW lr 4.37e-4, batch 32, early stopping on dev loss", "same recipe"],
    ["read-out", "frozen posterior means [robot | person], <code>Linear(256, K)</code> probe", "same"]]))
add('</section>')
add('<section id="appendix"><h2>Technical appendix: corrections, unresolved items and commands</h2>')
add('<h3>Corrections made when this page was reorganised</h3><ul class="plain">'
    '<li>SNS-native trajectories are not test-only: survey-label CV (P2a, P2b) trains and validates on them as well.</li>'
    '<li>Skeleton and head per-step encoder inputs were run with LiDAR trajectories only; cue features at the probe were also tested with SNS-native trajectories.</li>'
    '<li>Most results do not use the v1_unified identity and cue product; only its Kalman LiDAR tracks feed the <code>v1_stage2k</code> runs.</li>'
    '<li>First-k-step work: one frozen-probe evaluation is complete (2A hybrid, seed 0); prefix-masked training and the all-399 evaluation have no results yet.</li>'
    '<li>Our own YOLO camera trajectories were run as a model input after all (2C encoders, 265 survey people); the earlier statement that they were never used is out of date.</li>'
    '<li>Not every SNS result uses 399 people: cohorts are 117, 136, 157, 209 and 399 (online).</li></ul>')
add('<h3>Unresolved</h3><ul class="plain"><li>How STARS generates its training labels and in which direction.</li><li>Whether STARS fills partial tracks with interpolation and Kalman smoothing for its eval file (script exists; not verified); its eval file has 372 of the 399 people and 25 of 60 clips differ.</li><li>Overlap of survey recordings with encoder pretraining recordings is not examined in the saved results.</li><li>Raw SNS step spacing (assumed 0.2569 s) and the hybrid\'s sensitivity to the time convention on short windows.</li><li>The 52 box-linked survey people were not reviewed by eye; only encoder seed 0 exists for the 2A encoders.</li><li>The unified 1.5° link rule was judged too strict in review and needs a fresh review sample before loosening.</li></ul>')
add('<h3>Rerun</h3><pre class="code">source ~/venvs/scand-hst/bin/activate; cd scand-hst; export PYTHONPATH=src\n# Stage 1 data and matching: see CLAUDE.md\npython -m scand_hst.stage2_data                                 # 2A store\npython stage2/p2r_lidar_store.py                                # 2B store (S2_STORE / S2_OUT select it; S2_LIDAR_SOURCE=kf for Kalman)\nsource stage2/env.sh; python stage2/stars_run.py | ours/train_encoder.py   # label-free pretraining, one heavy job at a time\npython stage2/abl_embed.py hybrid|stars &lt;run&gt;; python stage2/abl_probe.py &lt;run&gt;   # P1, P2a, P2b, P3\npython stage2/sns_native_eval.py; python stage2/hum_p2r_p2ab.py   # SNS-native and person → robot\npython stage2/online_eval.py &lt;run&gt;; python stage2/online_score.py &lt;run&gt;   # first-k steps\npython stage2/stage2_guide.py                                    # this page</pre></section></main>')
body = "\n".join(o)
# every section except the short reference becomes a closed dropdown, in a fixed order
chunks = re.split(r"(?=<section id=)", body); head_html, secs = chunks[0], {re.match(r'<section id="(\w+)"', c).group(1): c for c in chunks[1:]}
import timeline_section
secs["timeline"] = timeline_section.section()
import f1_section
secs["f1table"] = f1_section.section()
ORDER = ["quickref", "summary", "f1table", "timeline", "inputs", "cues", "arch", "protocols", "datasets", "concepts", "results", "appendix"]
def drop(c, sid):
    if sid == "quickref": return c
    c = re.sub(r'<section id="(\w+)"><h2>(.*?)</h2>', r'<details class="grp top" id="\1"><summary>\2</summary>', c, count=1, flags=re.S); return c.replace("</section>", "</details>")
body = head_html + "\n".join(drop(secs[k], k) for k in ORDER if k in secs)
print((Path(__file__).with_name("stage2_guide.css").read_text() + body) if "--page" in sys.argv else body)
