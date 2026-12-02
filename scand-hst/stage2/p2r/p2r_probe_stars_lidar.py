"""Person->robot weak-label heads on frozen trajectory-only encoders (STARS release_m, hybrid release_m), tested on human q_person_action.

Declared before any test number was read: head = Linear(256,2) on [muRobot|muHuman]; training labels = SNS obstruction rule on the controlled-train people;
loss = cross-entropy with inverse-frequency class weights (rule-avoid is ~2% of people); full-batch Adam lr 1e-2, 400 epochs; epoch chosen by dev
(controlled-dev, rule labels) macro-F1 over the two classes; 3 head seeds. Encoders frozen, no retraining. Human test = 136 people / 55 clips,
q_person_action hard labels (avoid 18, not_consider 118, no other class has support). Primary hybrid input time = physical (as declared for the robot test);
train-grid time is a labelled sensitivity. The rule itself is scored on the same people as a baseline. Test never selects anything.
"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(_SELF.parents[1]))
from common import OUT, load_store, split_indices, target_nodes
from p2r_data import P2R

dev = "cuda"
st = load_store(); sp = split_indices(st); SRC = sys.argv[1]  # lidar | released  (rule-v2 label source for the same matched people)
Z = np.load(P2R / "lidar_rule_full.npz"); MATCH = Z["matched"]; rule = Z["label"] if SRC == "lidar" else Z["released_rule"]
t = pd.read_csv(P2R / "p2r_test.csv"); RP = pd.read_csv(P2R / "rule_v2_people.csv")[["clip", "person", "split", "v2"]]
t = t.merge(RP, on=["clip", "person"], how="left", validate="1:1"); t["rule_avoid"] = t["v2"].astype(int)
SPLIT = t["split"].values; yh = (t.label.values == 0).astype(int)  # 1 = avoid (all non-avoid humans are not_consider here)
assert set(np.unique(t.label)) <= {0, 4}


def f1s(y, p):
    out = {}
    for c, n in ((1, "avoid"), (0, "not_consider")):
        tp = ((y == c) & (p == c)).sum(); fp = ((y != c) & (p == c)).sum(); fn = ((y == c) & (p != c)).sum()
        pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
        out[n] = (pr, rc, 2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return out


def auroc(y, s):
    r = pd.Series(s).rank().values; n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def summ(y, p, s=None):
    f = f1s(y, p); m = {"n": int(len(y)), "n_avoid": int(y.sum()), "predicted_avoid": int(p.sum()), "accuracy": float((y == p).mean()), "avoid_P": float(f["avoid"][0]), "avoid_R": float(f["avoid"][1]),
                        "avoid_F1": float(f["avoid"][2]), "macro_F1_2": float((f["avoid"][2] + f["not_consider"][2]) / 2), "balanced_acc": float((f["avoid"][1] + f["not_consider"][1]) / 2)}
    if s is not None: m["auroc"] = auroc(y, s)
    return m


def fit(xtr, ytr, xdv, ydv, seed):
    g = torch.Generator().manual_seed(seed); lin = torch.nn.Linear(xtr.shape[1], 2)
    with torch.no_grad(): lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) * 0.01); lin.bias.zero_()
    lin = lin.to(dev); X, Y, XD = (torch.tensor(a, dtype=torch.float32, device=dev) for a in (xtr, ytr, xdv))
    w = torch.tensor(len(ytr) / (2 * np.maximum(np.bincount(ytr, minlength=2), 1)), dtype=torch.float32, device=dev)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-2); best, bs = -1, None
    for ep in range(400):
        opt.zero_grad(); torch.nn.functional.cross_entropy(lin(X), torch.tensor(ytr, device=dev), weight=w).backward(); opt.step()
        if ep % 10 == 9:
            with torch.no_grad(): f = f1s(ydv, lin(XD).argmax(1).cpu().numpy())
            m = (f["avoid"][2] + f["not_consider"][2]) / 2
            if m > best: best, bs = m, {k: v.clone() for k, v in lin.state_dict().items()}
    lin.load_state_dict(bs); return lin, best


def score(lin, x):
    with torch.no_grad(): lg = lin(torch.tensor(x, dtype=torch.float32, device=dev)); return (lg[:, 1] - lg[:, 0]).cpu().numpy(), lg.argmax(1).cpu().numpy()


models = {"stars": (OUT / "stars_release_m_s0/latents.npz", OUT / "sns_test/latents_stars.npy"),
          "hybrid_physical": (OUT / "hybrid_release_m_s0/latents.npz", OUT / "sns_test/latents_hybrid.npy"),
          "hybrid_traingrid": (OUT / "hybrid_release_m_s0/latents.npz", OUT / "sns_test/latents_hybrid_traingrid.npy")}
lab = {}; keepi = {}
for s in ("train", "dev", "test"):
    r, p, _ = target_nodes(st, sp[s]); mk_ = MATCH[r, p]; keepi[s] = np.where(mk_)[0]; lab[s] = rule[r, p].astype(int)[mk_]
print("matched-people rule-label support (not, avoid)", {s: [int((lab[s] == 0).sum()), int((lab[s] == 1).sum())] for s in lab})
res, scores = {}, {}
for name, (lp, tp) in models.items():
    L = np.load(lp); xt = np.load(tp); assert xt.shape == (len(t), 256)
    res[name] = {"in_distribution_test_rule": [], "human": [], "dev_f1": []}; scores[name] = []
    for seed in range(3):
        lin, dv = fit(L["train"][keepi["train"]], lab["train"], L["dev"][keepi["dev"]], lab["dev"], seed)
        s_i, p_i = score(lin, L["test"][keepi["test"]]); s_h, p_h = score(lin, xt); mk = SPLIT == "test"
        res[name]["dev_f1"].append(dv); res[name]["in_distribution_test_rule"].append(summ(lab["test"], p_i, s_i)); res[name]["human"].append(summ(yh[mk], p_h[mk], s_h[mk])); res[name].setdefault("human_all136", []).append(summ(yh, p_h, s_h)); scores[name].append((s_h, p_h))
rb = t.rule_avoid.values; MK = SPLIT == "test"; res["rule_baseline"] = {"human": summ(yh[MK], rb[MK]), "human_all136": summ(yh, rb)}
res["always_not_consider"] = {"human": summ(yh[MK], np.zeros(MK.sum(), int)), "human_all136": summ(yh, np.zeros_like(yh))}
# clip-level bootstrap: paired (hybrid - stars) and CI per model, seed-0 head, metrics avoid_F1 / macro_F1_2 / auroc
rng = np.random.default_rng(0); clips = t["clip"][MK].unique(); idx = {c: np.where((t["clip"].values == c) & MK)[0] for c in clips}
def boot(fn, n=1000):
    out = []
    for _ in range(n):
        ii = np.concatenate([idx[c] for c in rng.choice(clips, len(clips))]); out.append(fn(ii))
    a = np.array(out, float); return [float(np.nanmean(a)), float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]
def met(name, ii, k):
    s, p = scores[name][0]; m = summ(yh[ii], p[ii], s[ii]); return m[k]
res["bootstrap"] = {}
for k in ("macro_F1_2", "avoid_F1", "balanced_acc", "auroc"):
    for a, b in (("hybrid_physical", "stars"), ("hybrid_traingrid", "stars")):
        res["bootstrap"][f"{a}-{b}:{k}"] = boot(lambda ii: met(a, ii, k) - met(b, ii, k))
    for a in ("stars", "hybrid_physical", "hybrid_traingrid"): res["bootstrap"][f"{a}:{k}"] = boot(lambda ii: met(a, ii, k))
    res["bootstrap"][f"rule:{k}"] = boot(lambda ii: summ(yh[ii], rb[ii])[k] if k != "auroc" else float("nan"))
(P2R / f"p2r_stars_{SRC}_results.json").write_text(json.dumps(res, indent=1))
def mean(name, sect, k): return float(np.mean([r[k] for r in res[name][sect]]))
print("\nHUMAN q_person_action (136 people; avoid 18; always-not_consider acc %.3f)" % res["always_not_consider"]["human"]["accuracy"])
print("%-18s %6s %6s %6s %6s %6s %6s %6s" % ("model", "acc", "avP", "avR", "avF1", "mF1_2", "balAcc", "AUROC"))
for n in models: print("%-18s %6.3f %6.3f %6.3f %6.3f %6.3f %6.3f %6.3f  predAvoid %s" % (n, *[mean(n, "human", k) for k in ("accuracy", "avoid_P", "avoid_R", "avoid_F1", "macro_F1_2", "balanced_acc", "auroc")], [r["predicted_avoid"] for r in res[n]["human"]]))
h = res["rule_baseline"]["human"]; print("%-18s %6.3f %6.3f %6.3f %6.3f %6.3f %6.3f" % ("rule", h["accuracy"], h["avoid_P"], h["avoid_R"], h["avoid_F1"], h["macro_F1_2"], h["balanced_acc"]))
print("\nIN-DISTRIBUTION (controlled test, rule labels; n_avoid %d)" % res["stars"]["in_distribution_test_rule"][0]["n_avoid"])
for n in models: print("%-18s dev mF1 %.3f | test acc %.3f avF1 %.3f mF1_2 %.3f AUROC %.3f" % (n, np.mean(res[n]["dev_f1"]), *[mean(n, "in_distribution_test_rule", k) for k in ("accuracy", "avoid_F1", "macro_F1_2", "auroc")]))
print("\nbootstrap [mean, lo, hi]"); [print(" ", k, np.round(v, 3).tolist()) for k, v in res["bootstrap"].items() if "-" in k.split(":")[0] or k.startswith("rule")]
