"""Match STARS's eval file people to my survey people by POSITION (not votes): rotation-invariant robot->person distance at the first and last of the 20 steps (h5 edge_attr[:, 0:2] over 40 steps = robot->human relative position; mine = pos - robot in z). Then compare labels person by person.
Usage: python stage2/label_compare2.py (venv scand-hst)"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, h5py
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, str(Path(__file__).parent)); from common import OUT, WS
meta = pd.read_csv(OUT / "sns_native_all_filled/people.csv"); z = np.load(OUT / "sns_native_all_filled/sns_test_v1.npz")
SC = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
F = []
for e, s in zip(meta.episode, meta.slot):
    r, p = z["robot"][e][:, :2], z["pos"][e, s][:, :2]; d = np.linalg.norm(p - r, axis=1) * SC; F.append([d[0], d[10], d[19]])
F = np.array(F); print("my first/last distance (x scale %.3f) median" % SC, np.median(F, 0).round(2))
f = h5py.File(WS / "stars/data/social_nav_eval_combined.h5", "r"); names = sorted(f.keys(), key=lambda s: int(s.split("_")[1])); clips = sorted(meta["clip"].unique()); byc = {c: np.where(meta["clip"].values == c)[0] for c in clips}; H5 = {}
for n in names:
    g = f[n]; nt = g["node_type"][:]; ei = g["edge_index"][:]; ea = g["edge_attr"][:]; hum = np.where(nt == 1)[0]; ft = []
    for h in hum:
        k = int(np.where((ei[0] == 0) & (ei[1] == h))[0][0]); d = np.linalg.norm(ea[k, :, :2], axis=1); ft.append([d[0], d[20], d[39]])
    H5[n] = (np.array(ft), g["action_label"][:][hum])
print("h5 first/last distance median", np.median(np.concatenate([v[0] for v in H5.values()]), 0).round(2))
rows, det = [], []
for n in names:
    ft, hl = H5[n]; best = None
    for c in clips:
        Q = F[byc[c]]; D = np.abs(ft[:, None] - Q[None]).sum(2); r, cc = linear_sum_assignment(D); sc = D[r, cc].mean() + 5 * abs(len(ft) - len(Q))
        if best is None or sc < best[0]: best = (sc, c, r, cc, D)
    sc, c, r, cc, D = best; idx = byc[c][cc]
    for a, b in zip(r, idx): det.append(dict(sample=n, clip=c, person=int(meta.person[b]), h5_label=int(hl[a]), my_label=int(meta.label[b]), err=float(D[a, list(r).index(a) if False else cc[list(r).index(a)]])))
    rows.append(dict(sample=n, n_h5=len(ft), best_clip=c, n_clip=len(byc[c]), mean_err_m=float(sc)))
S = pd.DataFrame(rows); d = pd.DataFrame(det)
print("samples", len(S), "| distinct clips matched", S.best_clip.nunique(), "| samples with mean position error < 0.3 m:", int((S.mean_err_m < 0.3).sum()), "| < 1 m:", int((S.mean_err_m < 1).sum()))
g = d[d.err < 0.5]; print("people matched within 0.5 m (3-point distance error summed):", len(g), "of", len(d), "| label agreement", round((g.h5_label == g.my_label).mean(), 3))
print(pd.crosstab(g.h5_label, g.my_label)); print("clips never matched:", len(set(clips) - set(S.best_clip)))
S.to_csv(Path(__file__).resolve().parents[1] / "reports/label_compare2_samples.csv", index=False); d.to_csv(Path(__file__).resolve().parents[1] / "reports/label_compare2_people.csv", index=False)
