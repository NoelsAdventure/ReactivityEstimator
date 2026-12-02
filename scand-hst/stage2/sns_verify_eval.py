"""Check my reconstruction of the SNS human-labelled windows against STARS's own social_nav_eval_combined.h5.
Hypothesis: person center_x/center_y are in the robot frame of step 0; robot rows come from robot_global_poses re-expressed in that frame."""
import glob, importlib.util, json, sys
from pathlib import Path
import h5py, numpy as np
WS = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("ev", WS / "stars/src/dataloaders/socialnav_to_hdf5_eval.py"); ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
SNS = WS / "datasets/socialnav_sub/data"

def clip_arrays(c):
    L = json.loads((SNS / f"prompts/{c}/{c}_localized_obj_coords.json").read_text())
    rg = np.array([[float(r["center_x"]), float(r["center_y"]), float(r["yaw"])] for r in L["robot_global_poses"]])
    x0, y0, th0 = rg[0]; d = rg[:, :2] - [x0, y0]; ct, st = np.cos(th0), np.sin(th0)
    robot = np.stack([ct * d[:, 0] + st * d[:, 1], -st * d[:, 0] + ct * d[:, 1], np.arctan2(np.sin(rg[:, 2] - th0), np.cos(rg[:, 2] - th0))], 1).astype(np.float32)
    lab = L["tracking_id_to_annotated_label_id"]; tr = L["track_id_to_object_trajectory"]
    people = {}
    for tid, lid in sorted(lab.items(), key=lambda kv: kv[1]):
        a = np.full((10, 3), np.nan, np.float32)
        for d_ in tr[tid]: a[d_["timestep"]] = [float(d_["center_x"]), float(d_["center_y"]), float(d_["yaw"])]
        people[lid] = a
    return robot, people

if __name__ == "__main__":
    clips = sorted(p.name for p in (SNS / "human_labels").iterdir() if (p / "common_answers.json").exists())
    h = h5py.File(WS / "datasets/stars_release/social_nav_eval_combined.h5")
    samples = {}
    for k in h:
        g = h[k]; n = len(g["node_type"]) - 1
        ei, ea = g["edge_index"][:], g["edge_attr"][:]
        r2p = {int(j) - 1: ea[e] for e, (i, j) in enumerate(ei.T) if i == 0}
        samples[k] = (n, r2p, g.attrs["scene"])
    from scipy.optimize import linear_sum_assignment
    keys = list(samples); C = np.full((len(clips), len(keys)), 1e3)
    for ci, c in enumerate(clips):
        robot, people = clip_arrays(c); ids = sorted(people); full = [i for i in ids if np.isfinite(people[i]).all()]
        pr = np.stack([np.nan_to_num(people[i]) for i in ids])
        node_type, edge_index, ea = ev.build_graph(robot, pr)
        raw = {int(j) - 1: ea[e] for e, (i, j) in enumerate(edge_index.T) if i == 0}
        up = {j: ev.interpolate_edge_attr(raw[j][None])[0] for j in raw}
        for ki, k in enumerate(keys):
            n, r2p, scene = samples[k]
            if n != len(ids) or not full: continue
            cost = np.array([[np.abs(up[a] - r2p[b]).mean() for b in r2p] for a in range(len(ids))])
            C[ci, ki] = np.mean([cost[ids.index(i)].min() for i in full])
    r, cidx = linear_sum_assignment(C)
    out = {}
    for a_, b_ in zip(r, cidx):
        out[clips[a_]] = (keys[b_], float(C[a_, b_]), samples[keys[b_]][2] == clips[a_].rsplit("_", 1)[0])
    for c, v in out.items(): print(c, *v)
    ok = [v for v in out.values() if v[1] < 0.02]
    print("matched (<0.02):", len(ok), "of", len(clips), "| of those scene attr agrees:", sum(v[2] for v in ok), "| worst matched cost:", max(v[1] for v in ok))
    (WS / "datasets/scand_stars_aligned/v1_stage2/stage2a").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(WS / "datasets/scand_stars_aligned/v1_stage2/stage2a/sns_clip_to_eval_sample.json", "w"), indent=1)
