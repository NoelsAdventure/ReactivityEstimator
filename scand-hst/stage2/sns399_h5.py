"""Build the 399 SNS people into STARS's own graph format (stars/src/dataloaders/social_nav_converter_unified.py functions: positions/orientations -> pairwise edge_attr over the raw steps -> linear interpolation to 40 steps) so the RELEASED STARS encoder can embed them exactly like the 372-person eval file.
One graph per clip: robot + all of that clip's labelled people; gaps in a person's 10 raw steps filled with fill_raw (interpolate between observed steps, hold the ends), robot->person labels = highest SNS vote share. Output scratchpad/sns399.h5 (path printed). Usage: python stage2/sns399_h5.py OUT.h5 (venv scand-hst)"""
import sys; from pathlib import Path
import numpy as np, pandas as pd, h5py
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "stars/src/dataloaders"))
from common import OUT
from sns_verify_eval import clip_arrays
from sns_native_all import fill_raw
import social_nav_converter_unified as C
meta = pd.read_csv(OUT / "sns_native_all_filled/people.csv"); out = sys.argv[1]; n = 0
with h5py.File(out, "w") as hf:
    for c in sorted(meta["clip"].unique()):
        g = meta[meta["clip"] == c]; robot, people = clip_arrays(c); ids = list(g.person.astype(int)); lab = list(g.label.astype(int))
        pr = np.stack([fill_raw(people[i]) for i in ids]).astype(np.float32); robot = robot.astype(np.float32); N = 1 + len(ids)
        pos, ori = C.build_positions_orientations(robot, pr); ei, pairs = C.build_edge_index(N); ea = C.interpolate_edge_attr(C.build_edge_attr(pairs, pos, ori, robot.shape[0]), C.UNIFIED_TIMESTEPS)
        al = np.r_[-100, lab].astype(np.int64)
        C.write_combined_sample(hf, n, np.zeros((N, C.NODE_FEATURE_DIM), np.float32), C.build_node_type(N), np.ones((N, C.UNIFIED_TIMESTEPS), np.float32), ei, ea, np.array([-1., -1., -1.], np.float32), al, C.DATASET_SSUB_REAL, c); n += 1
print("samples", n, "people", len(meta), out)
