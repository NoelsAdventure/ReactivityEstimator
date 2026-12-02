"""Classifier variants on the frozen 2A latents, all 399 survey people, both directions, P3 (probe on STARS or rule-v2 labels) and P2a (survey labels, 5-fold CV grouped by recording).
Variants (same latents, same epoch selection on the dev rows, 3 head seeds averaged, 3 encoder seeds):
  linear            Linear(256, K) on the raw latents (the baseline of all399_eval.py)
  linear + standardised   features standardised with the training rows' mean and std
  linear + class weights  cross-entropy weighted by inverse class frequency of the training rows
  MLP               Linear(256,128) - ReLU - Dropout(0.2) - Linear(128,K)
  linear + soft labels    survey vote fractions as the training target (P2a only; person direction: [1 - avoid share, avoid share], class 1 = avoid)
Scores: AUROC for person -> robot (avoid vs rest), F1_3 for robot -> person. Paired differences against the baseline use the same clip bootstrap as all399_eval.py.
Usage: CUDA_VISIBLE_DEVICES=<gpu> python stage2/survey/classifier_variants_all399.py   -> v1_stage2/stage2a/humanlabel/classifier_variants.json"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(_SELF.parents[1]))
import all399_eval as E
import hum_eval as H
from common import OUT, metrics

dev = "cuda" if torch.cuda.is_available() else "cpu"
FAMS = {"hybrid, filled": ("hybrid_release_m", "sns_native_all_filled"), "hybrid, masked": ("hybrid_release_m", "sns_native_all"), "STARS, filled": ("stars_release_m", "sns_native_all_filled")}
KINDS = ["linear", "linear + standardised features", "linear + class weights", "MLP", "linear + soft labels"]
meta = E.meta


def dev_metric(y, pr, k):
    return metrics(y, pr)["macro_F1_3"] if k == 5 else float(np.mean([(pr[y == c] == c).mean() for c in (0, 1) if (y == c).any()]))


def train(kind, xt, yt, xd, yd, seed, k, soft=None):
    if kind == "linear + standardised features": m_, s_ = xt.mean(0), xt.std(0) + 1e-6; xt, xd = (xt - m_) / s_, (xd - m_) / s_
    torch.manual_seed(seed); d = xt.shape[1]
    net = torch.nn.Sequential(torch.nn.Linear(d, 128), torch.nn.ReLU(), torch.nn.Dropout(0.2), torch.nn.Linear(128, k)) if kind == "MLP" else torch.nn.Linear(d, k)
    if kind != "MLP":
        with torch.no_grad(): net.weight.copy_(torch.randn(net.weight.shape) * 0.01); net.bias.zero_()
    net = net.to(dev); X = torch.tensor(xt, dtype=torch.float32, device=dev); Xd = torch.tensor(xd, dtype=torch.float32, device=dev); Y = torch.tensor(yt, device=dev)
    w = None
    if kind == "linear + class weights":
        cnt = np.bincount(yt, minlength=k).astype(np.float32); w = torch.tensor(np.where(cnt > 0, cnt.sum() / np.maximum(cnt, 1) / max((cnt > 0).sum(), 1), 0.0), dtype=torch.float32, device=dev)
    T = torch.tensor(soft, dtype=torch.float32, device=dev) if (kind == "linear + soft labels" and soft is not None) else None
    opt = torch.optim.Adam(net.parameters(), lr=1e-3 if kind == "MLP" else 1e-2); best, st = -1, None
    for ep in range(400):
        net.train(); opt.zero_grad(); out = net(X)
        loss = -(T * torch.log_softmax(out, 1)).sum(1).mean() if T is not None else torch.nn.functional.cross_entropy(out, Y, weight=w)
        loss.backward(); opt.step()
        if ep % 10 == 9:
            net.eval()
            with torch.no_grad(): pr = net(Xd).argmax(1).cpu().numpy()
            sc = dev_metric(yd, pr, k)
            if sc > best: best, st = sc, {a: b.clone() for a, b in net.state_dict().items()}
    net.load_state_dict(st); net.eval()
    if kind == "linear + standardised features": return lambda x: torch.softmax(net(torch.tensor((x - m_) / s_, dtype=torch.float32, device=dev)), 1).detach().cpu().numpy()
    return lambda x: torch.softmax(net(torch.tensor(x, dtype=torch.float32, device=dev)), 1).detach().cpu().numpy()


def run(direction, tag, variant, seeds, kind):
    k = 5 if direction == "robot" else 2; y = E.yr if direction == "robot" else E.yp; out = {"P3": [], "P2a": []}
    soft = None
    if kind == "linear + soft labels" and direction == "person": a = meta.pa0.values.astype(np.float32); soft = np.stack([1 - a, a], 1)
    for s in seeds:
        run_ = f"{tag}_s{s}"; hl = np.load(OUT / run_ / f"human_latents_{variant}.npy"); lat = np.load(OUT / run_ / "latents.npz"); P3 = np.zeros((len(hl), k))
        if kind != "linear + soft labels":   # soft labels exist only for the survey-trained protocol
            for h in range(3): P3 += train(kind, lat["train"], E.Y[direction]["train"], lat["dev"], E.Y[direction]["dev"], h, k)(hl) / 3
        else: P3 = None
        P2 = np.zeros((len(y), k)) if (kind != "linear + soft labels" or soft is not None) else None
        if P2 is not None:
            for tr, dv, te in E.FOLDS:
                for h in range(3):
                    f = train(kind, hl[tr], y[tr], hl[dv], y[dv], h, k, soft[tr] if soft is not None else None); P2[te] += f(hl[te]) / 3
        out["P3"].append(P3); out["P2a"].append(P2)
    return out


if __name__ == "__main__":
    res = {}; key = {"robot": "F1_3", "person": "AUROC"}
    for fam, (tag, variant) in FAMS.items():
        res[fam] = {}
        for direction in ("person", "robot"):
            res[fam][direction] = {}; base = None
            for kind in KINDS:
                if kind == "linear + soft labels" and direction == "robot": continue
                P = run(direction, tag, variant, [0, 1, 2], kind); row = {}
                for prot in ("P3", "P2a"):
                    if P[prot][0] is None: continue
                    per = [E.score(direction, p)[key[direction]] for p in P[prot]]; ens = sum(P[prot]) / 3
                    row[prot] = {"per_seed": per, "mean": float(np.mean(per)), "ens": E.score(direction, ens)[key[direction]], "ens_ci": E.boot(direction, ens)}
                    if kind == "linear": base = base or {}; base[prot] = ens
                    elif base and prot in base:
                        d = []
                        for ix in E.BIDX:
                            f = (lambda a, b: H.auroc(E.yp[ix], a[ix][:, 1]) - H.auroc(E.yp[ix], b[ix][:, 1])) if direction == "person" else (lambda a, b: metrics(E.yr[ix], a[ix].argmax(1))["macro_F1_3"] - metrics(E.yr[ix], b[ix].argmax(1))["macro_F1_3"])
                            v = f(ens, base[prot]); d.append(v) if np.isfinite(v) else None
                        row[prot]["paired_vs_linear"] = [float(E.score(direction, ens)[key[direction]] - E.score(direction, base[prot])[key[direction]]), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
                res[fam][direction][kind] = row
                print(f"{fam:16s} {direction:6s} {kind:32s}", {p: (round(v["mean"], 3), [round(c, 3) for c in v.get("paired_vs_linear", [])]) for p, v in row.items()}, flush=True)
    (OUT / "humanlabel" / "classifier_variants.json").write_text(json.dumps(res, indent=1))
    print("done")
