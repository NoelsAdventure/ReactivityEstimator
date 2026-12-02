"""Build the blind human-verification page from reports/verify/*.jpg and reports/verify_key.json.

Answers are stored in the artifact db collection `verify` (doc id = item id: <episode>__<person>) as
{verdict: same|different|unsure, note, at}. The page never shows status, costs, labels or which items are decoys.
Usage: python -m scand_hst.verify_page   -> scand-hst/reports/verify_review.html
"""

import base64
import html
import json
from pathlib import Path

import cv2

REP = Path(__file__).resolve().parents[3] / "scand-hst/reports"


def small_jpeg(path):
    im = cv2.resize(cv2.imread(str(path)), (960, 540), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 72])
    return base64.b64encode(buf.tobytes()).decode()


def main():
    key = json.loads((REP / "verify_key.json").read_text())
    cards = []
    for n, k in enumerate(key, 1):
        cards.append(
            f'<article class="item" id="it-{html.escape(k["id"])}" data-id="{html.escape(k["id"])}">'
            f'<header><b>Item {n} of {len(key)}</b><span class="mono">{html.escape(k["episode"])} &middot; person {html.escape(k["person"])}</span></header>'
            f'<img loading="lazy" alt="Four frames of the episode with the STARS position and the matched box" src="data:image/jpeg;base64,{small_jpeg(REP / "verify" / (k["id"] + ".jpg"))}">'
            f'<p class="q">Is the green-boxed person the STARS person (the red cross)?</p>'
            f'<div class="row"><button type="button" data-v="same">Same person</button><button type="button" data-v="different">Different person</button>'
            f'<button type="button" data-v="unsure">Cannot tell</button><span class="state">Not answered</span></div>'
            f'<details><summary>Add a note</summary><textarea id="note-{n}" aria-label="Note for item {n}" placeholder="Optional"></textarea><button type="button" class="save">Save note</button></details>'
            f"</article>"
        )
    page = TEMPLATE.replace("__CARDS__", "\n".join(cards)).replace("__N__", str(len(key)))
    (REP / "verify_review.html").write_text(page)
    print("wrote", REP / "verify_review.html", f"{len(page) / 1e6:.1f} MB")


TEMPLATE = r"""<title>STARS Match Review</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
/* Layout: sticky progress bar, a short how-to, then one card per item. Each card is the evidence and three answers. */
:root {
  --bg: #f6f7f9; --surface: #ffffff; --fg: #1d2530; --muted: #5a6675; --line: #dde2e9;
  --accent: #0e6f8c; --accent-fg: #ffffff; --ok: #1f7a4d; --ok-bg: #e2f3ea; --bad: #a3322c; --bad-bg: #f8e1df; --warn: #9a5b00; --warn-bg: #fbeed5;
  --cross: #d62828; --box: #1f9d4d;
  --sans: "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif; --mono: "IBM Plex Mono", ui-monospace, "SF Mono", Menlo, monospace;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #12161c; --surface: #1a2029; --fg: #e6eaf0; --muted: #9aa6b5; --line: #2c3541;
  --accent: #5fc0dc; --accent-fg: #0d1a20; --ok: #6fd3a0; --ok-bg: #173325; --bad: #ef8f88; --bad-bg: #3b1b19; --warn: #f0b95e; --warn-bg: #3a2c12;
  --cross: #ff6b6b; --box: #5be08a; color-scheme: dark; } }
:root[data-theme="dark"] {
  --bg: #12161c; --surface: #1a2029; --fg: #e6eaf0; --muted: #9aa6b5; --line: #2c3541;
  --accent: #5fc0dc; --accent-fg: #0d1a20; --ok: #6fd3a0; --ok-bg: #173325; --bad: #ef8f88; --bad-bg: #3b1b19; --warn: #f0b95e; --warn-bg: #3a2c12;
  --cross: #ff6b6b; --box: #5be08a; color-scheme: dark; }
body { background: var(--bg); color: var(--fg); font-family: var(--sans); font-size: 15px; line-height: 1.55;
  padding-block: 0 64px; padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); }
.bar { position: sticky; top: env(safe-area-inset-top, 0px); z-index: 5; background: var(--bg); border-bottom: 1px solid var(--line); padding: 10px 0; margin-bottom: 18px; }
body::before { content: ""; position: fixed; inset: 0 0 auto; height: env(safe-area-inset-top, 0px); background: var(--bg); z-index: 10; }
.bar-in { max-width: 980px; margin: 0 auto; display: flex; flex-wrap: wrap; gap: 8px 16px; align-items: center; justify-content: space-between; }
.prog { font-weight: 600; font-variant-numeric: tabular-nums; } .track { flex: 1 1 160px; height: 6px; background: var(--line); border-radius: 3px; overflow: hidden; min-width: 120px; }
.track i { display: block; height: 100%; width: 0; background: var(--accent); }
.bar button { font: inherit; font-size: 13.5px; padding: 5px 10px; border-radius: 5px; border: 1px solid var(--line); background: var(--surface); color: var(--fg); cursor: pointer; }
main { max-width: 980px; margin: 0 auto; display: flex; flex-direction: column; gap: 22px; }
h1 { font-size: 26px; line-height: 1.2; margin: 6px 0 0; font-weight: 600; text-wrap: balance; }
h2 { font-size: 16px; margin: 0 0 6px; font-weight: 600; }
p { margin: 0 0 8px; max-width: 72ch; } .lede { color: var(--muted); }
.how { background: var(--surface); border: 1px solid var(--line); border-radius: 6px; padding: 14px 16px; display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px 24px; }
.how div p { margin: 0; font-size: 14px; } .key { display: inline-block; width: 12px; height: 12px; border-radius: 2px; vertical-align: -1px; margin-right: 6px; }
.item { background: var(--surface); border: 1px solid var(--line); border-radius: 6px; padding: 12px; display: flex; flex-direction: column; gap: 8px; min-width: 0; scroll-margin-top: 80px; }
.item header { display: flex; flex-wrap: wrap; gap: 4px 12px; justify-content: space-between; align-items: baseline; }
.mono { font-family: var(--mono); font-size: 12.5px; color: var(--muted); overflow-wrap: anywhere; }
.item img { display: block; width: 100%; height: auto; border-radius: 4px; border: 1px solid var(--line); background: #000; }
.q { font-weight: 500; margin: 2px 0 0; }
.row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.item button { font: inherit; font-size: 14.5px; padding: 8px 14px; border-radius: 5px; border: 1px solid var(--line); background: var(--bg); color: var(--fg); cursor: pointer; }
.item button:hover, .bar button:hover { border-color: var(--accent); }
.item button:focus-visible, .bar button:focus-visible, textarea:focus-visible, summary:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.item button[aria-pressed="true"] { background: var(--accent); color: var(--accent-fg); border-color: var(--accent); }
.item.done { border-color: var(--ok); }
.state { color: var(--muted); font-size: 12.5px; }
details { font-size: 14px; } summary { cursor: pointer; color: var(--muted); }
textarea { font: inherit; font-size: 14px; width: 100%; min-height: 48px; padding: 8px; margin: 6px 0; border-radius: 5px; border: 1px solid var(--line); background: var(--bg); color: var(--fg); resize: vertical; }
.note { color: var(--muted); font-size: 13px; max-width: 80ch; }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; scroll-behavior: auto !important; } }
</style>
<div class="bar"><div class="bar-in">
  <span class="prog" id="prog" aria-live="polite">0 of __N__ answered</span>
  <span class="track" aria-hidden="true"><i id="fill"></i></span>
  <button type="button" id="next">Go to next unanswered</button>
</div></div>
<main>
  <header>
    <h1>STARS match review</h1>
    <p class="lede">__N__ items, about 10 minutes. Each shows one STARS person placed on real camera frames. You say whether the boxed person is the one STARS describes. Your answers save as you go and Claude reads them back.</p>
  </header>
  <section class="how" aria-label="How to read an item">
    <div><h2>What you see</h2><p>Four frames from the same 5-second episode. The small square is a top-down view around the robot (triangle at the bottom, forward is up).</p></div>
    <div><h2>The two marks</h2><p><span class="key" style="background:var(--cross)"></span>Red cross: where STARS says the person is. It tends to sit a little below the feet and can be about a metre off. The dashed ring marks 1.5 m around it, so a match is plausible when the box is inside the ring. A red dot at the edge with a note means STARS puts the person outside the picture, usually very close below the frame.</p><p style="margin-top:6px"><span class="key" style="background:var(--box)"></span>Green box: the person I matched. In the square, white dot is STARS and green dot is the match.</p></div>
    <div><h2>How to answer</h2><p><b>Same person</b> when the boxed person is inside or touching the ring in most frames and the two dots stay together.</p><p style="margin-top:6px"><b>Different person</b> when the cross is on someone else, or the dots clearly separate. <b>Cannot tell</b> when people are close together, the person leaves view, or STARS is off the frame most of the time.</p></div>
  </section>
  <p class="note">Some items are deliberately wrong and some are borderline, and nothing on the card says which. Answer what you see. Do not look for the pattern.</p>
__CARDS__
</main>
<script>
(function () {
  var items = Array.prototype.slice.call(document.querySelectorAll('.item')), total = items.length;
  var prog = document.getElementById('prog'), fill = document.getElementById('fill'), nextBtn = document.getElementById('next');
  var cur = {}, dbRef = null;
  function count() { var n = 0; items.forEach(function (it) { if (it.classList.contains('done')) n++; }); prog.textContent = n + ' of ' + total + ' answered'; fill.style.width = (100 * n / total) + '%'; }
  function paint(it, d) {
    var v = d && d.verdict;
    Array.prototype.forEach.call(it.querySelectorAll('.row button'), function (b) { b.setAttribute('aria-pressed', b.dataset.v === v ? 'true' : 'false'); });
    var ta = it.querySelector('textarea'); if (d && document.activeElement !== ta) ta.value = d.note || '';
    it.classList.toggle('done', !!v);
    it.querySelector('.state').textContent = v ? 'Saved' : 'Not answered';
    count();
  }
  function lock(msg) { prog.textContent = msg; items.forEach(function (it) { Array.prototype.forEach.call(it.querySelectorAll('button,textarea'), function (e) { e.disabled = true; }); }); }
  function write(it, patch) {
    var id = it.dataset.id, d = Object.assign({}, cur[id] || {}, patch);
    it.querySelector('.state').textContent = 'Saving...';
    return dbRef.collection('verify').doc(id).set({ verdict: d.verdict || null, note: d.note || '', at: new Date().toISOString() })
      .catch(function (e) { it.querySelector('.state').textContent = 'Could not save (' + ((e && e.code) || 'error') + ')'; });
  }
  items.forEach(function (it) {
    Array.prototype.forEach.call(it.querySelectorAll('.row button'), function (b) {
      b.addEventListener('click', function () { if (dbRef) write(it, { verdict: b.dataset.v, note: it.querySelector('textarea').value }); });
    });
    it.querySelector('.save').addEventListener('click', function () { if (dbRef) write(it, { note: it.querySelector('textarea').value }); });
  });
  nextBtn.addEventListener('click', function () {
    var t = items.filter(function (it) { return !it.classList.contains('done'); })[0];
    if (t) t.scrollIntoView({ behavior: 'smooth', block: 'start' }); else prog.textContent = 'All ' + total + ' answered';
  });
  window.claude.use('db').then(function (db) {
    if (!db) { lock('Saving is not available in this view. Open the page signed in to answer.'); return; }
    dbRef = db;
    db.collection('verify').onSnapshot(function (snap) {
      snap.docs.forEach(function (doc) { cur[doc.id] = doc.data(); });
      items.forEach(function (it) { paint(it, cur[it.dataset.id]); });
    }, function (e) { lock('Saved answers could not be loaded (' + ((e && e.code) || 'error') + ').'); });
  }).catch(function () { lock('Saving is not available in this view.'); });
})();
</script>
"""

if __name__ == "__main__":
    main()
