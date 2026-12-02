"""Hard 'not avoiding' vetoes from the scenario analysis, applied on top of heuristics and estimators, SURVEY labels (399 people, 64 avoid).
Veto (fixed, nothing fitted): a person is NOT avoiding if
  (a) facing away: body facing cosine < -0.5 (> 120 deg from the bearing to the robot) at the last frame with a body cue, or no body cue at all; or
  (b) walking the robot's way: person speed >= 0.3 m/s and cosine(person velocity, robot velocity) > 0.7 (last 0.8 s).
Scored before / after the veto: rule-v2; rule-v3 (rule-v2 or head-on walker < 5 m); survey-label LR on STARS, STARS + cues, Hybrid, Hybrid + cues
(p2r_improve.run_lr, 5 folds grouped by recording, threshold from training recordings; seeds 0-2 averaged); P3 probes trained on the rule-v2 labels of
the STARS people (thresholds from survey training folds). The veto is applied to the predictions only (thresholds are not re-chosen).
Output reports/veto_heuristic_eval.json. Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; SNS_DIR=sns_native_all_filled PYTHONPATH=src:stage2 python stage2/p2r/veto_heuristic_eval.py"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import json
from pathlib import Path
src = (_SELF.parents[1] / "scenario_heuristic.py").read_text(); exec(src.split("GA, GB, GC")[0].replace("Path(__file__)", f'Path("{_SELF.parents[1] / "scenario_heuristic.py"}")'))
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(globals().get("__file__", "stage2/_")).resolve().parents if (p / "ours").is_dir())))  # scand-hst/ on the path for `ours`
from ours.cues import cue_feats10
import all399_eval as AE
# body facing with a missing flag (scenario_heuristic stores missing as 0)
bf = np.full(N, np.nan)
for i, (e, s_) in enumerate(zip(ee, ss)):
    ob = np.where(bok[e, s_])[0]
    if len(ob):
        j = ob[-1]; p = z["pos"][e, s_, j, :2]; r = z["robot"][e, j, :2]; bf[i] = np.cos(bb[e, s_, j] - np.arctan2(r[1] - p[1], r[0] - p[0]))
VETO = np.isnan(bf) | (bf < -0.5) | sameway
print(f"veto: {VETO.sum()} people ({int(y[VETO].sum())} of them survey-avoid) | facing away or no cue {(np.isnan(bf) | (bf < -0.5)).sum()} | same direction {sameway.sum()}")
headon = (pspd >= 0.3) & (cosv < -0.7)
def sc(p):
    s = scores(p.astype(int)); return {k: s[k] for k in ("F1", "ci", "precision", "recall", "called", "tp", "fp", "fn")}
res = {}
def both(name, preds):   # preds: list of prediction arrays (seeds) -> mean metrics before / after veto
    for tag, P in (("", preds), (" + veto", [p & ~VETO for p in preds])):
        S = [sc(p.astype(bool)) for p in P]; m = {k: float(np.mean([s[k] for s in S])) for k in ("F1", "precision", "recall", "called", "tp", "fp", "fn")}
        m["F1_per_seed"] = [s["F1"] for s in S]; m["ci_seed0"] = S[0]["ci"]; res[name + tag] = m
        print(f"{name + tag:42s} F1 {m['F1']:.3f}" + (f" (seeds {np.round(m['F1_per_seed'], 3).tolist()})" if len(S) > 1 else f" [{S[0]['ci'][0]:.2f},{S[0]['ci'][1]:.2f}]") + f"  P {m['precision']:.2f} R {m['recall']:.2f}  called {m['called']:.0f} (tp {m['tp']:.0f} fp {m['fp']:.0f} fn {m['fn']:.0f})")
both("rule-v2", [rule.astype(bool)]); both("rule-v3 (rule-v2 or head-on < 5 m)", [rule.astype(bool) | (headon & (dist < 5))])
cz2 = np.load(OUT / "sns_native_all_filled/cues.npz"); hok2, bok2 = np.isfinite(cz2["head"]), np.isfinite(cz2["body"])
F10 = cue_feats10(np.nan_to_num(cz2["head"]), np.nan_to_num(cz2["body"]), hok2, bok2, np.nan_to_num(z["pos"]), z["robot"][:, None])
CUE = np.hstack([F10[ee, ss], hok2[ee, ss].mean(-1)[:, None], bok2[ee, ss].mean(-1)[:, None]]).astype(np.float64)
for nm, xs in (("STARS", LAT["STARS"]), ("STARS + visual cues", [np.hstack([L, CUE]) for L in LAT["STARS"]]), ("Hybrid", LAT["hybrid"]), ("Hybrid + visual cues", [np.hstack([L, CUE]) for L in LAT["hybrid"]])):
    both(f"survey-LR {nm}", [run_lr([x])[1].astype(bool) for x in xs])
for tag, nm in (("stars_release_m", "STARS"), ("hybrid_release_m", "Hybrid")):
    P = []
    for s_ in range(3):
        lat = np.load(OUT / f"{tag}_s{s_}" / "latents.npz"); hl = np.load(OUT / f"{tag}_s{s_}" / "human_latents_sns_native_all_filled.npy"); S = 0
        for h in range(3):
            lin, _ = AE.fit_probe_k(lat["train"], AE.Y["person"]["train"], lat["dev"], AE.Y["person"]["dev"], h, 2); S = S + AE.pred_k(lin, hl)[:, 1] / 3
        P.append(run_fixed(S)[1].astype(bool))
    both(f"P3 (rule-v2-trained probe) {nm}", P)
R = _SELF.parents[2] / "reports"; json.dump({"veto_people": int(VETO.sum()), "veto_avoiders": int(y[VETO].sum()), "results": res}, open(R / "veto_heuristic_eval.json", "w"), indent=1, default=float)
