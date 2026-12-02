"""Blind review set for the cone pairing (cone_pair.py): is the LiDAR cluster found inside a camera box's viewing cone the same person, a different person, or not a person at all (wall, pole, object)?
Kinds (never shown; kept in reports/unify_review_3_key.json): in_fused (people the old matcher also linked; control), new (people only the cone pairing covers), offset (cluster centroid >= 1.2 m from the camera foot point), far (range >= 7 m).
Each card: two moments at least 1 s apart, cropped around the camera box (green) and the projected cluster (magenta, a person-sized box at the cluster centroid). Usage: python -m scand_hst.cone_review_set [--seed 3]"""
import argparse, json
import cv2, numpy as np, pandas as pd
from . import match_core as mc
from . import unify_assoc as A
from .unify_render import read_frames
from .unify_review_set import draw_tile, proj_box, TW, TH  # noqa: F401

WS = A.REP.parents[1]; B = WS / "datasets/scand_stars_aligned"; REP = A.REP; OUTD = REP / "unify_review_3"; QUOTA = {"in_fused": 14, "new": 24, "offset": 10, "far": 6}


def main(seed=3):
    d = pd.read_parquet(B / "v1_stage2f/cone_pairs.parquet"); d = d[d.found].copy(); fus = pd.read_csv(B / "v1_stage2f/stage2f/sns_native_all/people.csv"); fk = set(zip(fus["clip"], fus.person.astype(int)))
    per = d.groupby(["clip", "person", "recording"]).agg(n=("step", "size"), s0=("step", "min"), s1=("step", "max"), off=("x", "size")).reset_index()
    d["off"] = np.hypot(d.x - d.foot_x, d.y - d.foot_y); mo = d.groupby(["clip", "person"]).off.max().rename("max_off"); mr = d.groupby(["clip", "person"]).foot_range.mean().rename("mean_range")
    per = per.merge(mo, on=["clip", "person"]).merge(mr, on=["clip", "person"]); per = per[(per.n >= 4) & (per.s1 - per.s0 >= 3)]; per["in_fused"] = [(c, int(p)) in fk for c, p in zip(per["clip"], per.person)]
    rng = np.random.default_rng(seed); chosen = []; used = set()
    def pick(mask, kind, q):
        sub = per[mask & ~per.index.isin(used)].sample(frac=1.0, random_state=int(rng.integers(1 << 30)))
        for ix in sub.index[:q]: used.add(ix); chosen.append((ix, kind))
    pick(per.max_off >= 1.2, "offset", QUOTA["offset"]); pick(per.mean_range >= 7.0, "far", QUOTA["far"]); pick(per.in_fused, "in_fused", QUOTA["in_fused"]); pick(~per.in_fused, "new", QUOTA["new"])
    cal = A.calibration_refit(); OUTD.mkdir(exist_ok=True); key = []
    for rec, grp in per.loc[[ix for ix, _ in chosen]].groupby("recording"):
        cam = pd.read_parquet(mc.BULK / f"rec{rec}/camera_people.parquet"); lk = pd.read_csv(B / "v1_stage2b/stage2b/sns_box_link.csv")[["clip", "person", "truth"]]; items = []
        for ix, r in grp.iterrows():
            dd = d[(d["clip"] == r["clip"]) & (d.person == r.person)].sort_values("step"); a = dd.iloc[0]; b = dd.iloc[-1]
            for k in range(len(dd) - 1, -1, -1):
                if (dd.iloc[k].t_ns - a.t_ns) / 1e9 >= 1.0: b = dd.iloc[k]; break
            truth = int(lk[(lk["clip"] == r["clip"]) & (lk.person.astype(int) == int(r.person))].truth.iloc[0]); tr = cam[cam.track == truth].sort_values("t_ns"); rows = []
            for st in (a, b):
                j = int(np.argmin(np.abs(tr.t_ns.values - st.t_ns))); rows.append((st, tr.iloc[j]))
            items.append((ix, r, rows, truth))
        want = {int(g.img_msg) for _, _, rows, _ in items for _, g in rows}; imgs = read_frames(rec, want); fr2 = {}
        for ix, r, rows, truth in items:
            tiles = []
            for lab, (st, g) in zip("AB", rows):
                class F: pass
                f = F(); f.cg = g; f.other_cam = pd.DataFrame(columns=["x0", "y0", "x1", "y1"]); t = draw_tile(imgs[int(g.img_msg)], f, (st.x, st.y), cam, {}, rec, cal, [])
                cv2.putText(t, f"frame {lab}  step {int(st.step)}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2); tiles.append(t)
            iid = f"{rec}_{r['clip']}_p{int(r.person)}"; cv2.imwrite(str(OUTD / f"{iid}.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 80])
            kind = next(k for i2, k in chosen if i2 == ix); key.append({"id": iid, "rec": int(rec), "kind": kind, "cam_track": truth, "lidar_track": "cone", "n_steps": int(r.n), "max_offset_m": float(r.max_off), "mean_range_m": float(r.mean_range), "in_fused": bool(r.in_fused)})
        print(rec, len(items), flush=True)
    order = rng.permutation(len(key)); key = [key[i] for i in order]; (REP / "unify_review_3_key.json").write_text(json.dumps(key, indent=1)); print("items", len(key), pd.Series([k["kind"] for k in key]).value_counts().to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=3); main(ap.parse_args().seed)
