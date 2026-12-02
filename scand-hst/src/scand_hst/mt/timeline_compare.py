"""Merge hybrid / STARS (other chat) and MT scores on identical timeline windows; metrics vs the human label and JSON for the artifact.
Human label: timeline_people.csv human_avoid (174 plottable people, 53 avoid). In-clip = windows ending inside the 10-frame survey clip; end-of-clip = window ending nearest the clip end (<= 0.3 s).
Output: reports/timeline/compare_metrics.json, compare_data.json (per clip / person series)."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from scand_hst.mt.build_windows_vit import BEST

S2 = BEST.parent / "v1_stage2"; ROOT = BEST.parents[2] / "scand-hst"; R = ROOT / "reports" / "timeline"
EST = {"stars": "STARS", "hybrid": "Hybrid (STARS + visual cues)", "mt_zs": "MT zero-shot", "mt_zs_pose": "MT zero-shot + visual", "mt_ft": "MT fine-tuned", "mt_ft_pose": "MT fine-tuned + visual",
       "mt_scratch": "MT from scratch", "mt_scratch_pose": "MT from scratch + visual"}


def main():
    k = ["episode", "slot", "t_end_ns"]
    h = pd.read_csv(S2 / "stage2a/timeline_filled/scores.csv")[k + ["clip", "person", "t_rel_s", "n_obs", "p_avoid", "p_std"]].rename(columns={"p_avoid": "p_hybrid", "p_std": "s_hybrid"})
    s = pd.read_csv(S2 / "stage2a/timeline_filled/scores_stars.csv")[k + ["p_avoid"]].rename(columns={"p_avoid": "p_stars"})
    m = pd.read_csv(R / "mt_scores.csv"); mc = [c for c in m.columns if c.startswith("p_mt")] + ["has_pose", "coverage"]
    df = h.merge(s, on=k).merge(m[k + mc], on=k); assert len(df) == 5130
    ppl = pd.read_csv(S2 / "timeline/people.csv").set_index(["clip", "person"]); tp = pd.read_csv(R / "timeline_people.csv").set_index(["clip", "person"])
    df = df[[(c, p) in tp.index for c, p in zip(df["clip"], df["person"])]].copy()
    df["human_avoid"] = [bool(tp.loc[(c, p), "human_avoid"]) for c, p in zip(df["clip"], df["person"])]; df["vote"] = [float(tp.loc[(c, p), "vote_avoid"]) for c, p in zip(df["clip"], df["person"])]
    df["c0"] = [ppl.loc[(c, p), "clip_t0"] for c, p in zip(df["clip"], df["person"])]; df["c1"] = [ppl.loc[(c, p), "clip_t1"] for c, p in zip(df["clip"], df["person"])]
    df["in_clip"] = (df.t_end_ns >= df.c0) & (df.t_end_ns <= df.c1 + 3e8)
    cols = [f"p_{e}" for e in EST]; out = {"n_people": int(df.groupby(["clip", "person"]).ngroups), "n_avoid": int(df[df.human_avoid].groupby(["clip", "person"]).ngroups), "estimators": {}}
    last = df[df.in_clip].assign(d=lambda x: (x.t_end_ns - x.c1).abs()).sort_values("d").groupby(["clip", "person"]).head(1); last = last[last.d <= 3e8]
    for e in EST:
        c = f"p_{e}"; ok = last[~last[c].isna()]; g = df[~df[c].isna()]
        ins = g[g.in_clip].groupby(["clip", "person", "human_avoid"])[c].mean().reset_index(); outs = g[~g.in_clip].groupby(["clip", "person", "human_avoid"])[c].mean().reset_index()
        out["estimators"][e] = dict(name=EST[e], people=int(ok.shape[0]), n_avoid=int(ok.human_avoid.sum()),
                                    auroc_end_of_clip=float(roc_auc_score(ok.human_avoid, ok[c])) if ok.human_avoid.nunique() > 1 else None,
                                    mean_in_clip_avoid=float(ins[ins.human_avoid][c].mean()), mean_in_clip_not=float(ins[~ins.human_avoid][c].mean()),
                                    mean_outside_avoid=float(outs[outs.human_avoid][c].mean()), mean_outside_not=float(outs[~outs.human_avoid][c].mean()), max=float(g[c].max()))
    # same people for all (those with pose) to make the AUROC comparable
    both = last.dropna(subset=cols); out["common_people"] = int(len(both)); out["common_avoid"] = int(both.human_avoid.sum())
    for e in EST: out["estimators"][e]["auroc_common"] = float(roc_auc_score(both.human_avoid, both[f"p_{e}"]))
    (R / "compare_metrics.json").write_text(json.dumps(out, indent=1))
    clips = {}
    for (clip, per), g in df.sort_values("t_end_ns").groupby(["clip", "person"]):
        t0 = g.t_end_ns.min(); r = lambda a: [None if np.isnan(x) else round(float(x), 3) for x in a]
        clips.setdefault(clip, []).append(dict(person=int(per), avoid=bool(g.human_avoid.iloc[0]), vote=round(float(g.vote.iloc[0]), 3), t=[round(float(x), 3) for x in (g.t_end_ns - t0) * 1e-9],
                                               clip0=round(float((g.c0.iloc[0] - t0) * 1e-9), 3), clip1=round(float((g.c1.iloc[0] - t0) * 1e-9), 3), pose=bool(g.has_pose.mean() > 0.5), **{e: r(g[f"p_{e}"].to_numpy()) for e in EST}))
    (R / "compare_data.json").write_text(json.dumps({"est": EST, "clips": clips}))
    print(json.dumps({e: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items() if k != "name"} for e, d in out["estimators"].items()}, indent=0)[:3500]); print({k: out[k] for k in ("n_people", "n_avoid", "common_people", "common_avoid")})
    print("clips", len(clips), "bytes", len(json.dumps({"est": EST, "clips": clips})))


if __name__ == "__main__":
    main()
