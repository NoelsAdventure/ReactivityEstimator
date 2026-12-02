"""Blind review page for camera <-> LiDAR links, built from reports/unify_review/*.jpg and unify_review_key.json with the STARS review's template (verify_page.TEMPLATE).
Answers go to the artifact db collection `linkreview` (doc id = item id) as {verdict: same|different|unsure, note, at}. The page never shows kinds, scores or which items are decoys.
Usage: python -m scand_hst.unify_review_page -> scand-hst/reports/unify_review.html"""
import base64, html, json, re
import cv2
from .verify_page import TEMPLATE
from . import unify_assoc as A

REP = A.REP
HEAD = """<main>
  <header>
    <h1>Camera-LiDAR link review</h1>
    <p class="lede">__N__ items, about 10 minutes. Each shows one person the camera detected (green box) and one person the LiDAR detected (magenta box), at two moments at least a second apart where possible. You say whether they are the same person. Your answers save as you go and Claude reads them back.</p>
  </header>
  <section class="how" aria-label="How to read an item">
    <div><h2>What you see</h2><p>Two crops of the same recording, a moment apart (frame A and frame B, with times). The crop is centred on the two boxes.</p></div>
    <div><h2>The boxes</h2><p><span class="key" style="background:#3cbe3c"></span>Green: the camera detection. <span class="key" style="background:#c828dc"></span>Magenta: where the LiDAR sees a person at that moment, drawn as a person-sized box standing on the ground (about 0.6 m wide, 1.7 m tall). Grey: other camera detections. Light blue: other LiDAR persons.</p><p style="margin-top:6px">The magenta box is projected with an approximate camera model, so it can sit a little to the side or higher or lower than the person, and more so for people far away.</p></div>
    <div><h2>How to answer</h2><p><b>Same person</b> when the magenta box is on the green-boxed person in both frames and moves with them.</p><p style="margin-top:6px"><b>Different person</b> when it sits on someone else (for example the neighbour) or stays behind while the person moves on. <b>Cannot tell</b> when the person is hidden, the crowd is too dense or the magenta box is outside the crop.</p></div>
  </section>
  <p class="note">Some items are deliberately wrong and some are borderline, and nothing on the card says which. Answer what you see. Do not look for the pattern.</p>
__CARDS__
</main>"""


def small_jpeg(path):
    im = cv2.imread(str(path)); ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 78]); return base64.b64encode(buf.tobytes()).decode()


def main(tag=""):
    head = HEAD
    if tag == "_3":
        head = head.replace("one person the LiDAR detected (magenta box)", "the LiDAR points found inside the camera box's viewing cone (magenta box)").replace('<p class="note">', '<p class="note"><b>Not a person:</b> choose it when the magenta box sits on a wall, pole or other object. ', 1)
    key = json.loads((REP / f"unify_review{tag}_key.json").read_text()); cards = []
    for n, k in enumerate(key, 1):
        cards.append(f'<article class="item" id="it-{html.escape(k["id"])}" data-id="{html.escape(k["id"])}">'
                     f'<header><b>Item {n} of {len(key)}</b><span class="mono">recording {k["rec"]} &middot; camera track {k["cam_track"]} &middot; LiDAR track {k["lidar_track"]}</span></header>'
                     f'<img loading="lazy" alt="Two moments of the same scene with the camera box in green and the LiDAR person in magenta" src="data:image/jpeg;base64,{small_jpeg(REP / f"unify_review{tag}" / (k["id"] + ".jpg"))}">'
                     f'<p class="q">Is the magenta LiDAR box on the green-boxed person?</p>'
                     f'<div class="row"><button type="button" data-v="same">Same person</button><button type="button" data-v="different">Different person</button><button type="button" data-v="unsure">Cannot tell</button><span class="state">Not answered</span></div>'
                     f'<details><summary>Add a note</summary><textarea id="note-{n}" aria-label="Note for item {n}" placeholder="Optional"></textarea><button type="button" class="save">Save note</button></details></article>')
    if tag == "_3": cards = [c.replace('<button type="button" data-v="unsure">', '<button type="button" data-v="notperson">Not a person (wall or object)</button><button type="button" data-v="unsure">') for c in cards]
    t = TEMPLATE.replace("<title>STARS Match Review</title>", "<title>Camera LiDAR Link Review</title>")
    t = re.sub(r"<main>.*?__CARDS__\n</main>", lambda m: head, t, flags=re.S).replace("collection('verify')", f"collection('linkreview{tag.strip('_')}')")
    assert "linkreview" in t and "Camera-LiDAR link review" in t and "STARS match review" not in t
    page = t.replace("__CARDS__", "\n".join(cards)).replace("__N__", str(len(key))); (REP / f"unify_review{tag}.html").write_text(page); print("wrote", REP / f"unify_review{tag}.html", f"{len(page) / 1e6:.1f} MB", len(key), "items")


if __name__ == "__main__":
    import sys; main(sys.argv[1] if len(sys.argv) > 1 else "")
