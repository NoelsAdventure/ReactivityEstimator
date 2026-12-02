"""Re-tune rule-v3 + veto on the SURVEY labels (399 people, 64 avoid) without over-fitting: thresholds chosen on the training recordings of each of the
5 recording-grouped folds (p2r_improve FOLDS), scored on the held-out recordings; the veto is fixed (body facing cos < -0.5 or no body cue, or walking the
robot's way: speed >= 0.3 m/s and velocity cosine > 0.7).
A (seconds-based rule-v2): velocities from the last 0.8 s; closest approach within a look-ahead of H s < CPA m AND closing speed > CL m/s.
B (head-on walker): speed >= 0.3 m/s AND velocity cosine with the robot < COS AND distance < D m (or B switched off).
avoid = (A or B) and not veto. Grid: CPA {0.75, 1.0, 1.25, 1.5, 1.75}, CL {0.2, 0.4, 0.6}, H {2, 3, 4}; B: off or D {2, 3, 4, 5} x COS {-0.7, -0.85}.
Reports the honest CV F1 (thresholds per fold) and, for reading, the setting chosen on all 399 people. Output reports/tune_rule_v3.json.
Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; SNS_DIR=sns_native_all_filled PYTHONPATH=src:stage2 python stage2/p2r/tune_rule_v3.py"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import json, itertools
from pathlib import Path
_s = Path("stage2/scenario_heuristic.py").read_text(); exec(_s.split("GA, GB, GC")[0].replace("Path(__file__)", 'Path("stage2/scenario_heuristic.py").resolve()'))
bf = np.full(N, np.nan)
for i, (e, s_) in enumerate(zip(ee, ss)):
    ob = np.where(bok[e, s_])[0]
    if len(ob): j = ob[-1]; p_ = z["pos"][e, s_, j, :2]; r_ = z["robot"][e, j, :2]; bf[i] = np.cos(bb[e, s_, j] - np.arctan2(r_[1] - p_[1], r_[0] - p_[0]))
VETO = np.isnan(bf) | (bf < -0.5) | sameway
# seconds-based closest approach for several look-aheads, closing speed (m/s) from the last 0.8 s
REL = np.zeros((N, 2)); RELV = np.zeros((N, 2))
for i, (e, s_) in enumerate(zip(ee, ss)):
    t = z["t_s"][e].astype(float); p = z["pos"][e, s_, :, :2].astype(float); r = z["robot"][e, :, :2].astype(float)
    k = int(np.where(t >= t[-1] - 0.8)[0][0]); dt = t[-1] - t[k]; REL[i] = p[-1] - r[-1]; RELV[i] = (p[-1] - p[k]) / dt - (r[-1] - r[k]) / dt
def cpa_h(H):
    tc = np.clip(-(REL * RELV).sum(1) / ((RELV * RELV).sum(1) + 1e-9), 0, H); return np.linalg.norm(REL + RELV * tc[:, None], axis=1)
CPA = {H: cpa_h(H) for H in (2, 3, 4)}; CLOSE = close   # close = -(rel . relv)/|rel| from scenario_heuristic (last 0.8 s)
headon_cos = cosv; walking = pspd >= 0.3
GRID = [(c, cl, H, b) for c in (0.75, 1.0, 1.25, 1.5, 1.75) for cl in (0.2, 0.4, 0.6) for H in (2, 3, 4) for b in [None] + [(D, C) for D in (2, 3, 4, 5) for C in (-0.7, -0.85)]]
def pred(par):
    c, cl, H, b = par; A = (CPA[H] < c) & (CLOSE > cl); B = (walking & (headon_cos < b[1]) & (dist < b[0])) if b else np.zeros(N, bool); return ((A | B) & ~VETO).astype(int)
P = {par: pred(par) for par in GRID}
cv = np.zeros(N, int); chosen = []
for tr, te in FOLDS:
    best = max(GRID, key=lambda par: (f1(y[tr], P[par][tr]), -P[par][tr].sum())); chosen.append(best); cv[te] = P[best][te]
s_cv = scores(cv); best_all = max(GRID, key=lambda par: (f1(y, P[par]), -P[par].sum())); s_all = scores(P[best_all])
ref = {"rule-v2 (step-based)": rule.astype(int), "rule-v2 + veto": (rule.astype(bool) & ~VETO).astype(int), "rule-v3 + veto (old: rule-v2 or head-on < 5 m)": ((rule.astype(bool) | (walking & (cosv < -0.7) & (dist < 5))) & ~VETO).astype(int)}
for n, p in ref.items(): s = scores(p); print(f"{n:52s} F1 {s['F1']:.3f} [{s['ci'][0]:.2f},{s['ci'][1]:.2f}]  P {s['precision']:.2f} R {s['recall']:.2f}  called {s['called']}")
print(f"{'TUNED rule-v3 + veto (thresholds per fold, honest)':52s} F1 {s_cv['F1']:.3f} [{s_cv['ci'][0]:.2f},{s_cv['ci'][1]:.2f}]  P {s_cv['precision']:.2f} R {s_cv['recall']:.2f}  called {s_cv['called']}")
fmt = lambda par: f"A: CPA<{par[0]} m & closing>{par[1]} m/s (look-ahead {par[2]} s); B: " + ("off" if par[3] is None else f"head-on (cos<{par[3][1]}) & dist<{par[3][0]} m")
for k_, c_ in enumerate(chosen): print(f"   fold {k_}: {fmt(c_)}")
print(f"{'setting chosen on all 399 (optimistic, for reading)':52s} F1 {s_all['F1']:.3f}  P {s_all['precision']:.2f} R {s_all['recall']:.2f}  called {s_all['called']} | {fmt(best_all)}")
json.dump({"cv": s_cv, "chosen_per_fold": [fmt(c) for c in chosen], "best_all": {"setting": fmt(best_all), **s_all}, "reference": {n: scores(p) for n, p in ref.items()}}, open("reports/tune_rule_v3.json", "w"), indent=1, default=float)
