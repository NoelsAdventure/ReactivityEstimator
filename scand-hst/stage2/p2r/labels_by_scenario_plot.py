"""Labels per motion/facing scenario: survey vs rule-v2 on the 399 survey people (avoid share + who agrees), and rule-v2 on the 3,672 heuristic-set people.
Inputs: reports/labels_by_scenario_survey.csv (from the survey groups of error_strata_survey.py), reports/error_strata_heuristic.csv.
Output: reports/labels_by_scenario.png. Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; python stage2/p2r/labels_by_scenario_plot.py"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
S = pd.read_csv("reports/labels_by_scenario_survey.csv"); H = pd.read_csv("reports/error_strata_heuristic.csv").drop_duplicates(["grouping", "group"])
G = ["approach", "walking direction vs robot", "body facing (camera)"]
fig, ax = plt.subplots(len(G), 2, figsize=(15, 4.4 * len(G)), gridspec_kw={"width_ratios": [1.3, 1]})
for r, g in enumerate(G):
    s = S[S.grouping == g]; labs = list(s.group); x = np.arange(len(labs)); h = H[H.grouping == g].set_index("group").reindex(labs)
    a = ax[r, 0]; W = 0.27
    b1 = a.bar(x - W, s.survey_share, W, color="#2ca02c", label="SURVEY label (majority vote), survey people")
    b2 = a.bar(x, s.rulev2_share, W, color="#1f77b4", label="rule-v2 HEURISTIC, same survey people")
    b3 = a.bar(x + W, h.true_share, W, color="#9ecae1", label="rule-v2 HEURISTIC, 3,672 heuristic-set people")
    for bars, cnt in ((b1, s.survey_avoid), (b2, s.rulev2_avoid), (b3, h.true_avoid)):
        for bb, c in zip(bars, cnt):
            if np.isfinite(bb.get_height()): a.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 0.01, f"{int(c) if np.isfinite(c) else '–'}", ha="center", fontsize=7.5)
    a.set_xticks(x); a.set_xticklabels([f"{l}\nsurvey {n} · heur. {int(hn) if np.isfinite(hn) else 0}" for l, n, hn in zip(labs, s.n, h.n)], fontsize=8.5)
    a.set_ylabel("share labelled avoid\n(numbers = avoid count)"); a.set_ylim(0, max(0.65, float(np.nanmax([s.survey_share.max(), s.rulev2_share.max(), h.true_share.max()])) + 0.1)); a.grid(axis="y", alpha=.3)
    a.set_title(f"{g}: how many are labelled avoid", fontsize=10)
    if r == 0: a.legend(fontsize=8, loc="upper left")
    c = ax[r, 1]
    c.bar(x, s.both_avoid, 0.6, color="#555", label="avoid in BOTH labels")
    c.bar(x, s.survey_only, 0.6, bottom=s.both_avoid, color="#2ca02c", label="SURVEY avoid only (rule-v2 says not)")
    c.bar(x, s.rule_only, 0.6, bottom=s.both_avoid + s.survey_only, color="#1f77b4", label="rule-v2 avoid only (survey says not)")
    for i, (bo, so, ro, ag) in enumerate(zip(s.both_avoid, s.survey_only, s.rule_only, s.agree)): c.text(i, bo + so + ro + 0.5, f"agree {ag:.0%}", ha="center", fontsize=8)
    c.set_xticks(x); c.set_xticklabels(labs, fontsize=8.5); c.set_ylabel("survey people"); c.grid(axis="y", alpha=.3)
    c.set_ylim(0, (s.both_avoid + s.survey_only + s.rule_only).max() * 1.2 + 1); c.set_title(f"{g}: survey vs rule-v2 on the same 399 people", fontsize=10)
    if r == 0: c.legend(fontsize=8, loc="upper right")
fig.suptitle("Labels per scenario: SURVEY (human majority vote, 399 SocialNav-SUB people, 64 avoid) vs HEURISTIC rule-v2\n"
             "groups from the observed window: approach = closing speed (±0.2 m/s), direction = person vs robot velocity cosine (±0.7; standing < 0.3 m/s), facing = camera body yaw vs bearing to robot (±0.7)", fontsize=10)
plt.tight_layout(rect=(0, 0, 1, 0.95)); plt.savefig("reports/labels_by_scenario.png", dpi=120); print("saved")
