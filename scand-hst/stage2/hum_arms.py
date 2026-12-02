"""Tier-A arms for the human-label estimators: probe variants on frozen latents (CPU only). See hum_eval.py for folds and metrics.
P3-style arms never see a human label. CV arms train on human labels of outer-train recordings only; the inner dev recordings pick the epoch and the one hyper-parameter.
Usage: S2_STORE=.. S2_OUT=.. python stage2/hum_arms.py        -> humanlabel/arms_<direction>.npz (out-of-fold probabilities per arm and encoder run) """
import json, os, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
from common import OUT, metrics
import hum_eval as H

DEV = os.environ.get("HUM_DEVICE", "cpu"); torch.set_num_threads(8); SEEDS = (0, 1, 2); TAG = os.environ.get("HUM_TAG", "m"); SUF = "" if TAG == "m" else "_" + TAG  # encoder set: m = baselines, sw = short-window augmented
RUNS = {"stars": [f"stars_lidar_{TAG}_s{i}" for i in range(3)], "hybrid": [f"hybrid_lidar_{TAG}_s{i}" for i in range(3)]}
K = {"robot": 5, "person": 2}


def dev_metric(direction, y, probs):
    pred = probs.argmax(1)
    if direction == "robot": return metrics(y, pred)["macro_F1_3"]
    pos, neg = y == 1, y == 0  # balanced accuracy over present classes
    r = [(pred[m] == c).mean() for m, c in ((pos, 1), (neg, 0)) if m.any()]; return float(np.mean(r))


def train_head(direction, Xtr, Ytr, Xdv, ydv, wtr=None, kind="lin", wd=0.0, init=None, l2=0.0, epochs=300, seed=0):
    """Full-batch Adam on soft targets Ytr [n,K] (one-hot for hard labels), optional per-sample weights, optional L2 pull toward `init` (linear only); epoch picked on (Xdv, ydv)."""
    g = torch.Generator().manual_seed(seed); d, k = Xtr.shape[1], Ytr.shape[1]
    if kind == "mlp": net = torch.nn.Sequential(torch.nn.Linear(d, 64), torch.nn.ReLU(), torch.nn.Dropout(0.2), torch.nn.Linear(64, k))
    else:
        net = torch.nn.Linear(d, k)
        with torch.no_grad():
            if init is None: net.weight.copy_(torch.randn(net.weight.shape, generator=g) * 0.01); net.bias.zero_()
            else: net.weight.copy_(init[0]); net.bias.copy_(init[1])
    net = net.to(DEV); xt, yt = torch.tensor(Xtr, dtype=torch.float32, device=DEV), torch.tensor(Ytr, dtype=torch.float32, device=DEV); xd = torch.tensor(Xdv, dtype=torch.float32, device=DEV)
    w = torch.ones(len(xt), device=DEV) if wtr is None else torch.tensor(wtr, dtype=torch.float32, device=DEV); w = w / w.mean()
    opt = torch.optim.Adam(net.parameters(), lr=3e-3 if kind == "mlp" else 1e-2, weight_decay=wd); best, state = -1.0, None
    for ep in range(epochs):
        net.train(); opt.zero_grad(); loss = (-(yt * torch.log_softmax(net(xt), 1)).sum(1) * w).mean()
        if init is not None and l2 > 0: loss = loss + l2 * ((net.weight - init[0].to(DEV)) ** 2).sum()
        loss.backward(); opt.step()
        if ep % 10 == 9 or ep == epochs - 1:
            net.eval()
            with torch.no_grad(): m = dev_metric(direction, ydv, torch.softmax(net(xd), 1).cpu().numpy())
            if m > best: best, state = m, {a: b.clone() for a, b in net.state_dict().items()}
    net.load_state_dict(state); net.eval(); return net, best


def probs(net, X):
    with torch.no_grad(): return torch.softmax(net(torch.tensor(X, dtype=torch.float32, device=DEV)), 1).cpu().numpy()


def onehot(y, k): return np.eye(k, dtype=np.float32)[y]


def kin(robot, person, p_obs=slice(0, 10)):
    """Kinematic features on 10 observation rows (step-0 frame): closest approach (const velocity, rule-v2 style), closing speed, distances, speeds, motion directions vs the bearing to the robot."""
    r, p = robot[..., p_obs, :2], person[..., p_obs, :2]; n = r.shape[-2] - 1
    rv, pv = (r[..., -1, :] - r[..., 0, :]) / n, (p[..., -1, :] - p[..., 0, :]) / n; rel0 = p[..., 0, :] - r[..., 0, :]; relv = pv - rv
    tc = np.clip(-(rel0 * relv).sum(-1) / ((relv * relv).sum(-1) + 1e-9), 0, 20); cpa = np.linalg.norm(rel0 + relv * tc[..., None], axis=-1)
    d = np.linalg.norm(p - r, axis=-1); closing = -(rel0 * relv).sum(-1) / (np.linalg.norm(rel0, axis=-1) + 1e-9)
    ang = lambda a, b: np.arctan2(a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0], (a * b).sum(-1))
    a1, a2 = ang(pv, -rel0), ang(pv, rv)
    return np.stack([cpa, closing, d[..., 0], d[..., -1], d.min(-1), d[..., -1] - d[..., 0], np.linalg.norm(pv, axis=-1), np.linalg.norm(rv, axis=-1), np.cos(a1), np.sin(a1), np.cos(a2), np.sin(a2), np.linalg.norm(relv, axis=-1)], -1).astype(np.float32)


def kin_features():
    s, sp, _, r = H.store(); out = {}
    for k in ("train", "dev", "test"): out[k] = kin(s["robot"][r[k][0]], s["pos"][r[k][0], r[k][1]])
    z = np.load(H.D / "sns_test_v1.npz"); idx = np.rint(np.linspace(0, 19, 10)).astype(int)  # human windows: 10 rows spanning the same 2.3 s as STARS rows 0..9
    out["human"] = kin(z["robot"][robot_idx := H.robot_meta.episode.values][:, idx], z["pos"][H.robot_meta.episode.values, H.robot_meta.slot.values][:, idx], slice(None)); return out


def run(direction):
    s, sp, Y, _ = H.store(); k = K[direction]; folds = H.outer_folds(); yh = H.Y_H[direction]; KF = kin_features(); res = {}
    shuf = np.random.default_rng(0).permutation(len(yh))
    for fw, runs in RUNS.items():
        for run_ in runs:
            lat = np.load(OUT / run_ / "latents.npz"); hl = np.load(OUT / run_ / "human_latents.npy"); arms = {}
            def feats(use_kin):
                tr, dv, te, hu = lat["train"], lat["dev"], lat["test"], hl
                if use_kin: tr, dv, te, hu = (np.concatenate([a, KF[b]], 1) for a, b in ((tr, "train"), (dv, "dev"), (te, "test"), (hu, "human")))
                mu, sd = tr.mean(0), tr.std(0) + 1e-6; return [(a - mu) / sd for a in (tr, dv, hu)]
            for use_kin in (False, True):
                Xtr, Xdv, Xh = feats(use_kin); tag = "_kin" if use_kin else ""
                cw = 1.0 / np.maximum(np.bincount(Y[direction]["train"], minlength=k), 1); cw = cw[Y[direction]["train"]]
                variants = [("lin", {})] if use_kin else [("lin", {}), ("lin_cw", {"wtr": cw}), ("mlp", {"kind": "mlp"})]
                nets = {}
                for name, kw in variants:
                    ps = []
                    for sd_ in SEEDS:
                        net, _ = train_head(direction, Xtr, onehot(Y[direction]["train"], k), Xdv, Y[direction]["dev"], seed=sd_, **kw); ps.append(probs(net, Xh)); nets.setdefault(name, []).append(net)
                    arms[f"P3_{name}{tag}"] = np.mean(ps, 0)
                base = nets["lin"]  # STARS-label linear probes (3 head seeds), initialisation for two-stage and prior shift
                for cvname in ("h_only", "h_only_shuffled", "prior_shift", "two_stage", "mixed"):
                    if use_kin and cvname not in ("mixed", "two_stage"): continue
                    out = np.zeros((len(yh), k), np.float32); shuffled = cvname.endswith("_shuffled"); ysel = yh[shuf] if shuffled else yh
                    for tr, dv, te in folds:
                        hs = onehot(ysel, k) if (direction == "person" or shuffled) else H.SOFT
                        if cvname.startswith("h_only"):
                            ps = [probs(train_head(direction, Xh[tr], hs[tr], Xh[dv], ysel[dv], seed=sd_)[0], Xh[te]) for sd_ in SEEDS]
                        elif cvname == "prior_shift":
                            pi_h = (np.bincount(ysel[tr], minlength=k) + 1.0) / (len(tr) + k); pi_s = np.bincount(Y[direction]["train"], minlength=k) / len(Y[direction]["train"]) + 1e-6
                            ps = []
                            for net in base:
                                p = probs(net, Xh[te]) * (pi_h / pi_s); ps.append(p / p.sum(1, keepdims=True))
                        elif cvname == "two_stage":
                            ps = []
                            for i, sd_ in enumerate(SEEDS):
                                init = (base[i].weight.detach().clone(), base[i].bias.detach().clone()); cand = []
                                for l2 in (1e-1, 1e-2, 1e-3):
                                    net, m = train_head(direction, Xh[tr], hs[tr], Xh[dv], ysel[dv], init=init, l2=l2, seed=sd_); cand.append((m, l2, net))
                                ps.append(probs(max(cand, key=lambda c: c[0])[2], Xh[te]))
                        else:  # mixed: STARS train people + human inner-train people (upweighted)
                            ps = []
                            for sd_ in SEEDS:
                                cand = []
                                for wh in (1.0, 5.0, 20.0):
                                    X = np.concatenate([Xtr, Xh[tr]]); Yc = np.concatenate([onehot(Y[direction]["train"], k), hs[tr]]); w = np.concatenate([np.ones(len(Xtr)), np.full(len(tr), wh)])
                                    net, m = train_head(direction, X, Yc, Xh[dv], ysel[dv], wtr=w, seed=sd_); cand.append((m, wh, net))
                                ps.append(probs(max(cand, key=lambda c: c[0])[2], Xh[te]))
                        out[te] = np.mean(ps, 0)
                    arms[f"CV_{cvname}{tag}"] = out
            res[run_] = arms; print(direction, run_, {a: round(H.score(direction, yh, p)["F1_3" if direction == "robot" else "AUROC"], 3) for a, p in arms.items()}, flush=True)
    d = OUT / "humanlabel"; d.mkdir(exist_ok=True)
    np.savez_compressed(d / f"arms_{direction}{SUF}.npz", **{f"{r_}|{a}": p for r_, arms in res.items() for a, p in arms.items()})


if __name__ == "__main__":
    for dr in (sys.argv[1:] or ["robot", "person"]): run(dr)
