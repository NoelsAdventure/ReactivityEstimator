"""Frozen-latent behaviour evaluation for the ACI-attention sweep (store heuristic labels, controlled recording-grouped split).
Directions: person->robot = rule-v2 avoid vs not (2 classes); robot->person = 5 STARS classes, headline macro-F1 over avoid/follow/not_consider (F1_3).
Probe = the existing linear head (all399_eval.fit_probe_k: Linear(256, k), full-batch Adam 400 epochs, unweighted cross-entropy; epoch chosen
every 10 by balanced accuracy (k=2) or F1_3 (k=5)); 3 head seeds, probabilities averaged.
  --dev  (q0 selection): epoch chosen on every 4th TRAIN recording (inner validation), probe fit on the other train recordings, scored on DEV.
         Dev labels never touch the probe. Primary selection metric (predeclared): person->robot macro-F1 (avoid, not avoid); tie-breaker: lower
         dev cross-entropy of the same probe.
  --test (final, after q0 is locked): the existing protocol: fit on train, epoch chosen on dev, scored on TEST.
Usage: S2_STORE=.../v1_stage2_fc/stage2_v1.npz S2_OUT=.../v1_stage2_fc/stage2a S2_T=32 python stage2/aci_attn_eval.py --dev run1 [run2 ...]"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from common import OUT, load_store, split_indices, target_nodes, metrics
from p2r_data import rule_v2


def fit_probe_k(xt, yt, xd, yd, seed, k):
    """Verbatim copy of all399_eval.fit_probe_k (importing that module loads the survey tables)."""
    import torch
    g = torch.Generator().manual_seed(seed); lin = torch.nn.Linear(xt.shape[1], k)
    with torch.no_grad(): lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) * 0.01); lin.bias.zero_()
    lin = lin.to("cuda"); X = torch.tensor(xt, dtype=torch.float32, device="cuda"); Yt = torch.tensor(yt, device="cuda"); Xd = torch.tensor(xd, dtype=torch.float32, device="cuda"); opt = torch.optim.Adam(lin.parameters(), lr=1e-2); best, st = -1, None
    for ep in range(400):
        opt.zero_grad(); torch.nn.functional.cross_entropy(lin(X), Yt).backward(); opt.step()
        if ep % 10 == 9:
            with torch.no_grad(): pr = lin(Xd).argmax(1).cpu().numpy()
            m = metrics(yd, pr)["macro_F1_3"] if k == 5 else float(np.mean([(pr[yd == c] == c).mean() for c in (0, 1) if (yd == c).any()]))
            if m > best: best, st = m, {a: b.clone() for a, b in lin.state_dict().items()}
    lin.load_state_dict(st); return lin, best

store = load_store(); sp = split_indices(store)
rule = rule_v2(store["robot"][:, None, :10, :2], store["pos"][:, :, :10, :2]) & store["person_valid"]
NODES = {s: target_nodes(store, sp[s]) for s in ("train", "dev", "test")}
Y = {"person": {s: rule[r, p].astype(int) for s, (r, p, _) in NODES.items()}, "robot": {s: lab for s, (_, _, lab) in NODES.items()}}
# rule_v2 gives 1 = avoid; for the 2-class probe class 0 = not avoid, class 1 = avoid
REC = {s: store["recording"][NODES[s][0]] for s in NODES}
trr = np.array(sorted(np.unique(REC["train"]))); INNER = np.isin(REC["train"], trr[3::4])
SEEDS = (0, 1, 2)


def score(y, P, k):
    pr = P.argmax(1); nll = float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1))))
    if k == 2:
        f = []
        for c in (0, 1):
            tp = ((pr == c) & (y == c)).sum(); f.append(float(2 * tp / max((pr == c).sum() + (y == c).sum(), 1)))
        cm = np.zeros((2, 2), int); np.add.at(cm, (y, pr), 1)
        return {"macro_F1": float(np.mean(f)), "F1_avoid": f[1], "F1_not_avoid": f[0], "nll": nll, "confusion": cm.tolist(), "n": int(len(y)), "n_avoid": int(y.sum())}
    m = metrics(y, pr); return {"F1_3": m["macro_F1_3"], "per_class_f1": {c: v["f1"] for c, v in m["per_class"].items()}, "nll": nll, "confusion": m["confusion"], "n": int(len(y))}


def evaluate(run, mode):
    lat = np.load(OUT / run / "latents.npz"); res = {}
    for direction, k in (("person", 2), ("robot", 5)):
        yt = Y[direction]["train"]; P = 0
        for s in SEEDS:
            if mode == "dev": lin, _ = fit_probe_k(lat["train"][~INNER], yt[~INNER], lat["train"][INNER], yt[INNER], s, k); X = lat["dev"]
            else: lin, _ = fit_probe_k(lat["train"], yt, lat["dev"], Y[direction]["dev"], s, k); X = lat["test"]
            import torch
            with torch.no_grad(): P = P + torch.softmax(lin(torch.tensor(X, dtype=torch.float32, device="cuda")), 1).cpu().numpy() / len(SEEDS)
        res[f"{direction}->{'robot' if direction == 'person' else 'person'}"] = score(Y[direction][mode], P, k)
    (OUT / run / f"aci_eval_{mode}.json").write_text(json.dumps(res, indent=1)); return res


if __name__ == "__main__":
    mode = "test" if "--test" in sys.argv else "dev"
    for r in [a for a in sys.argv[1:] if not a.startswith("--")]:
        o = evaluate(r, mode); pr, rp = o["person->robot"], o["robot->person"]
        print(f"{r} [{mode}] p->r macroF1 {pr['macro_F1']:.3f} (avoid F1 {pr['F1_avoid']:.3f}, nll {pr['nll']:.3f}) | r->p F1_3 {rp['F1_3']:.3f} (nll {rp['nll']:.3f})", flush=True)
