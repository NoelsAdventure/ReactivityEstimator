"""Arm B2 (STARS): end-to-end fine-tuning of a pretrained STARS encoder with the label loss. Linear(256,5) head on [muRobot | muHuman] posterior means, cross-entropy on the STARS training labels
(no reconstruction term), encoder lr 1e-4, head lr 1e-2, batch 32 episodes, up to 30 epochs, early stopping on dev macro-F1_3 (patience 5). Human labels are never used here.
Writes <tag>_s<seed>/ft_result.json and ft_human_probs.npy. Usage: S2_STORE=.. S2_OUT=.. python stage2/training/abl_finetune_stars.py --seed 0 --gpu 1 [--from stars_lidar_m]"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(_SELF.parents[1])); sys.path.insert(0, str(_SELF.parents[3] / "stars/src"))
import stars_run as S
from common import OUT, load_store, metrics, split_indices

ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--gpu", type=int, default=1); ap.add_argument("--from", dest="src", default="stars_lidar_m")
ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--patience", type=int, default=5); a = ap.parse_args()
dev = torch.device(f"cuda:{a.gpu}"); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
store = load_store(); sp = split_indices(store); model = S.build_model(dev); model.load_state_dict(torch.load(OUT / f"{a.src}_s{a.seed}" / "best.pt", map_location=dev)); head = torch.nn.Linear(256, 5).to(dev)
sha0 = None
opt = torch.optim.AdamW([{"params": model.parameters(), "lr": 1e-4, "weight_decay": 1e-4}, {"params": head.parameters(), "lr": 1e-2, "weight_decay": 0.0}])
z = np.load(OUT / "sns_lidar" / "sns_test_v1.npz"); hstore = {k: z[k] for k in z.files}; hcache = {}; hidx = np.arange(len(hstore["robot"]))
meta = pd.read_csv(OUT / "sns_lidar" / "people_robot.csv"); yh = meta["label"].values


def person_feats(m, st, sub, cache):
    d = S.make_batch(st, sub, dev, cache); mu, _ = m.encoder(S.enc_input(d)); out, ofs = [], 0
    for b, i in enumerate(sub):
        n = int(st["person_valid"][i].sum()); out.append(torch.cat([mu["robot"][b].expand(n, -1), mu["bystander"][ofs:ofs + n]], 1)); ofs += n
    return torch.cat(out)


def labels(st, sub): return torch.tensor(np.concatenate([st["label"][i][st["person_valid"][i]] for i in sub]).astype(int), device=dev)


@torch.no_grad()
def predict(st, idx, cache, bs=64):
    model.eval(); P = []
    for k in range(0, len(idx), bs): P.append(torch.softmax(head(person_feats(model, st, idx[k:k + bs], cache)), 1).cpu().numpy())
    return np.concatenate(P)


best, bad, state, t0 = -1.0, 0, None, time.time(); log = []
for ep in range(1, a.epochs + 1):
    model.train(); perm = rng.permutation(sp["train"]); tl = 0.0
    for k in range(0, len(perm), 32):
        sub = perm[k:k + 32]; loss = torch.nn.functional.cross_entropy(head(person_feats(model, store, sub, None)), labels(store, sub))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 1.0); opt.step(); tl += loss.item() * len(sub)
    pd_ = predict(store, sp["dev"], None).argmax(1); yd = np.concatenate([store["label"][i][store["person_valid"][i]] for i in sp["dev"]]).astype(int); f = metrics(yd, pd_)["macro_F1_3"]
    log.append({"epoch": ep, "train_loss": tl / len(perm), "dev_F1_3": f}); print(f"ep {ep} loss {tl / len(perm):.4f} dev F1_3 {f:.3f} {time.time() - t0:.0f}s", flush=True)
    if f > best: best, bad, state = f, 0, ({k: v.clone() for k, v in model.state_dict().items()}, {k: v.clone() for k, v in head.state_dict().items()})
    else:
        bad += 1
        if bad >= a.patience: break
model.load_state_dict(state[0]); head.load_state_dict(state[1])
pt = predict(store, sp["test"], None); yt = np.concatenate([store["label"][i][store["person_valid"][i]] for i in sp["test"]]).astype(int)
ph = predict(hstore, hidx, hcache); ph_people = np.concatenate([ph[sum(int(hstore["person_valid"][j].sum()) for j in range(e)) + s_: sum(int(hstore["person_valid"][j].sum()) for j in range(e)) + s_ + 1] for e, s_ in zip(meta.episode.values, meta.slot.values)])
run = OUT / f"stars_lidar_ft_s{a.seed}"; run.mkdir(exist_ok=True); np.save(run / "ft_human_probs.npy", ph_people)
res = {"P1_F1_3": metrics(yt, pt.argmax(1))["macro_F1_3"], "P3_F1_3": metrics(yh, ph_people.argmax(1))["macro_F1_3"], "best_dev_F1_3": best, "epochs_run": len(log), "from": a.src, "log": log}
(run / "ft_result.json").write_text(json.dumps(res, indent=1)); print({k: v for k, v in res.items() if k != "log"})
