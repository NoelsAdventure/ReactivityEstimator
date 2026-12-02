"""Reference boxes of SocialNav-SUB: every stored box of every surveyed person (tracking ids listed in tracking_id_to_annotated_label_id), pixel xyxy on the original 1280x720 frame.
Step k of clip <rec>_<robot>_<start> is frame <start+k>.jpg in datasets/socialnav_sub/data/front_view/<clip>/.  Output: reports/sns_det/refs.csv (clip, person(label id), tid, step, frame, x0,y0,x1,y1, valid).
Usage: python -m scand_hst.sns_det_refs [--overlay]  (overlays: reports/sns_det/overlays/)"""
import json, sys
from pathlib import Path
import csv
DATA = Path("/home/nail/Noel/social-nav/datasets/socialnav_sub/data"); OUT = Path("/home/nail/Noel/social-nav/scand-hst/reports/sns_det"); W, H = 1280, 720


def frame_path(clip, step):
    return DATA / "front_view" / clip / f"{int(clip.rsplit('_', 1)[1]) + step}.jpg"


def load():
    rows = []
    for d in sorted((DATA / "prompts").iterdir()):
        f = d / f"{d.name}_localized_obj_coords.json"
        if not f.exists(): continue
        L = json.loads(f.read_text()); lab = L["tracking_id_to_annotated_label_id"]; tr = L["track_id_to_object_trajectory"]
        for tid, lid in lab.items():
            for s in tr.get(tid, []):
                x0, y0, x1, y1 = s["bbox"]; rows.append(dict(clip=d.name, person=int(lid), tid=int(tid), step=int(s["timestep"]), frame=int(d.name.rsplit("_", 1)[1]) + int(s["timestep"]), x0=x0, y0=y0, x1=x1, y1=y1, valid=int(x1 > x0 and y1 > y0)))
    return rows


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); rows = load()
    with open(OUT / "refs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    ppl = {(r["clip"], r["person"]) for r in rows}; clips = {r["clip"] for r in rows}
    print("clips", len(clips), "people", len(ppl), "boxes", len(rows), "valid", sum(r["valid"] for r in rows), "missing frames", sum(not frame_path(r["clip"], r["step"]).exists() for r in rows))
    if "--overlay" in sys.argv:
        import cv2, random; (OUT / "overlays").mkdir(exist_ok=True); random.seed(0)
        for r in random.sample(rows, 8):
            im = cv2.imread(str(frame_path(r["clip"], r["step"]))); cv2.rectangle(im, (r["x0"], r["y0"]), (r["x1"], r["y1"]), (0, 255, 0), 3)
            cv2.putText(im, f'{r["clip"]} p{r["person"]} step {r["step"]} {im.shape[1]}x{im.shape[0]}', (10, 30), 0, 1, (0, 255, 255), 2); cv2.imwrite(str(OUT / "overlays" / f'{r["clip"]}_p{r["person"]}_s{r["step"]}.jpg'), im)
