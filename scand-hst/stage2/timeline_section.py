"""Guide section: the estimator over time next to the human label. Figures from reports/timeline (timeline_plot.py), embedded as quantised PNG data URIs."""
import base64, io, json
from pathlib import Path
import pandas as pd
from PIL import Image

R = Path(__file__).resolve().parents[1] / "reports/timeline"

def uri(p):
    im = Image.open(p).convert("RGB").quantize(48, dither=Image.NONE); b = io.BytesIO(); im.save(b, "PNG", optimize=True); return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()

def section():
    t = pd.read_csv(R / "timeline_people.csv"); a, n = t[t.human_avoid], t[~t.human_avoid]; clips = sorted(p.stem for p in R.glob("*.png") if p.stem != "summary")
    q = f'The survey label covers about 2.4 s. Here the estimator is run for as long as each person stays in camera view ({len(t)} people, {len(clips)} clips).'
    xs = pd.read_csv(R.parents[1] / "../datasets/scand_stars_aligned/v1_stage2/stage2a/timeline_extra/scores.csv")
    figs = f'<figure><figcaption>All {len(clips)} clips in one video (a title card before each clip; {xs.groupby(["clip", "person"]).ngroups} unlabelled people tracked in grey)</figcaption><video controls preload="none" style="max-width:100%" src="/_blob/061fa65652fb69e43e6ed44b2bc3e4c5"></video></figure>'
    figs += '<figure><figcaption>The same clips scored with the retrained STARS encoder (3 seeds) and the same kind of probe (rule-v2 labels, 3 head seeds). Same layout; its scores run somewhat higher than the hybrid\'s (highest 0.72 for labelled people, 0.81 for unlabelled).</figcaption><video controls preload="none" style="max-width:100%" src="/_blob/3166c1c2dda6d5ea9b30331f9946706c"></video></figure>'
    tab = "<table><tr><th></th><th>people</th><th>median seconds seen</th><th>mean P(avoid) in the labelled clip</th><th>mean P(avoid) outside it</th></tr>" + "".join(
        f"<tr><td>{nm}</td><td>{len(d)}</td><td>{d.seen_s.median():.1f}</td><td>{d.in_clip.mean():.3f}</td><td>{d.outside.mean():.3f}</td></tr>" for nm, d in (("human label: avoid", a), ("human label: not avoid", n))) + "</table>"
    return (f'<section id="timeline"><h2>Estimator over time, next to the human label<span class="q">{q}</span></h2>'
        '<p class="caption">Setup. People are every clip that has at least one person-action "avoid" person, plus that clip\'s other labelled people (30 clips, 230 people; 174 can be plotted, the other 56 have fewer than 3 usable positions). '
        'Each person is followed through their ByteTrack camera track (139 people); position comes from the ViTDet-H + HMR2 box on the same image (+0.22 m forward correction, 30 m limit). The 91 people without a track keep only their 10 survey positions. '
        'Windows follow the survey format (10 steps at 0.2569 s, gaps interpolated, at least 3 observed steps, past only) every 0.2569 s. Estimator = hybrid HST encoder (3 seeds) + the linear probe trained on rule-v2 labels (3 head seeds); the line is the mean of the 9 combinations, the band is ±1 std.</p>'
        '<p class="caption"><b>Label.</b> The survey has one judgement per person for the 10-frame clip only. Inside the clip the black line is the annotator vote share for "avoid". Before and after, the hatched band repeats that value as an <b>assumption</b>; no label exists there.</p>'
        f'<figure><img alt="summary" src="{uri(R / "summary.png")}"></figure>' + tab +
        '<p class="caption">Check. A window ending at the clip end reproduces the survey-window score (rank correlation 0.995 for survey-only people, 0.90 for camera-track people); AUROC on these end-of-clip windows is 0.81 (all 174), 0.805 (camera-track people), against 0.82 for the survey windows.</p>'
        '<ul class="plain"><li>Grey = every other camera track in the same time range (no human label; the label-free P(avoid) is shown only for reference). They are scored in separate windows from the labelled people, so the labelled scores are unchanged; many grey tracks are fragments of the same person.</li><li>Seen for a median of 4.6 s (middle half 2.3 to 6.9 s); 44% over 5 s, 17% over 10 s. Most plots therefore cover a few seconds beyond the clip, not minutes.</li>'
        '<li>The estimator was only validated on 2.4 s windows. What it does earlier or later is shown, not evaluated.</li>'
        '<li>Why scores stay below 0.5 (highest in all windows: 0.58): the probe is trained on rule-v2 labels, where only 17% of examples are positive, so its probabilities follow that base rate, and nothing recalibrates them to the human vote share. AUROC only measures ranking, so 0.5 is not a meaningful cut-off here. Rule-v2 also differs from the human judgement: it fires when a constant-velocity path passes within 1.75 m and closes in.</li>'
        '<li>Avoid-labelled people have low agreement (mean vote share 0.54), so the black line is often far below 1.</li>'
        '<li>HMR2 positions beyond about 16 m are not validated; in the plots those windows sit in the early, far part of each track.</li></ul>'
        f'<details class="grp sub"><summary>The videos (hybrid, then STARS)<span class="q">all clips in one: camera boxes, bird\'s-eye view, and P(avoid) of every person over time; grey = people with no human label</span></summary>{figs}</details></section>')
