"""Compare the regenerated result JSONs (reports/) with the versions committed in git.
Label / rule / count numbers must match exactly (they do not depend on training). Model numbers must match exactly when the encoders came from
get_checkpoints.sh, and within a tolerance (default 0.05 F1/AUROC, about one seed standard deviation) when they were retrained.
Usage: python reproduce/check_results.py [auto | exact | <tolerance>]"""
import json, subprocess, sys
from pathlib import Path

SCAND = Path(__file__).resolve().parents[1]; DONE = SCAND / "logs/reproduce/done"
FILES = ["compare_encoders_heuristic_v3veto.json", "compare_encoders_heuristic_v3veto_mt.json", "compare_encoders_heuristic_v3veto_4.json",
         "f1_distance_v3train_survey.json", "f1_distance_v3train_survey_4.json", "f1_distance_v3train_survey_agree50.json", "f1_distance_survey_cv4.json",
         "v3veto_transfer_survey.json", "f1_by_observed_steps.json", "scenario_f1_survey2.json"]
EXACT_KEYS = ("rule", "Heuristic", "label_info", "avoid_per_bin", "n_per_bin", "true_share", "train_avoid", "train_people", "survey_avoid", "people", "bins")


def leaves(x, path=()):
    if isinstance(x, dict):
        for k, v in x.items(): yield from leaves(v, path + (str(k),))
    elif isinstance(x, list):
        for i, v in enumerate(x): yield from leaves(v, path + (str(i),))
    elif isinstance(x, (int, float)) and not isinstance(x, bool): yield path, float(x)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "auto"
    retrained = any(DONE.glob("train_*"))
    tol = 0.0 if mode == "exact" or (mode == "auto" and not retrained) else (0.05 if mode == "auto" else float(mode))
    print(f"encoders {'retrained' if retrained else 'from released checkpoints'}; model-number tolerance {tol}")
    fails = 0
    for f in FILES:
        new_p = SCAND / "reports" / f
        try: old = json.loads(subprocess.run(["git", "show", f"HEAD:scand-hst/reports/{f}"], cwd=SCAND, capture_output=True, text=True, check=True).stdout)
        except subprocess.CalledProcessError: print(f"[----] {f}: not committed, skipped"); continue
        if not new_p.exists(): print(f"[MISS] {f}: not regenerated"); fails += 1; continue
        new = dict(leaves(json.loads(new_p.read_text()))); worst, n_bad = 0.0, 0
        for path, v in leaves(old):
            if path not in new: continue
            t = 1e-9 if any(k in "/".join(path) for k in EXACT_KEYS) else max(tol, 1e-9)
            d = abs(new[path] - v) if v == v and new[path] == new[path] else 0.0
            worst = max(worst, d); n_bad += d > t
        ok = n_bad == 0; fails += not ok
        print(f"[{'ok' if ok else 'DIFF'}  ] {f}: max |diff| {worst:.3g}" + ("" if ok else f", {n_bad} numbers outside tolerance"))
    print("ALL RESULTS REPRODUCED" if fails == 0 else f"{fails} file(s) differ")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
