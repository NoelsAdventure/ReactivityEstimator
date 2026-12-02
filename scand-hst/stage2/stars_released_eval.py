"""Run STARS's OWN released encoder (datasets/stars_release/best_model_optuna.pt, hgnn_combined_v2 HGNNCombinedVAE) the way STARS evaluates it: frozen encoder -> per-human-node latent -> linear probe 128->5 trained on the released
combined_v1.h5 SocialNav-SUB train labels (split_indices_final.pt) -> 5-class softmax, ARGMAX (no 0.5 threshold) -> per-class F1 on social_nav_eval_combined.h5 (the human-labelled survey). Reports F1 avoid, macro-3 (avoid/follow/not_consider), 5-class macro, weighted.
STARS never ships a trained probe, so the probe is refit here (3 probe seeds, epoch picked on the val split by macro-3 F1). Usage: CUDA_VISIBLE_DEVICES=1 python stage2/stars_released_eval.py (venv scand-hst)"""
import sys, json
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from sklearn.metrics import f1_score
S = Path(__file__).resolve().parents[2] / "stars/src"; sys.path.insert(0, str(S))
from torch_geometric.loader import DataLoader
from dataloaders.unified_graph_dataset_v1 import UnifiedGraphDataset
from models.hgnn_combined_v2 import HGNNCombinedVAE
D = S.parent / "data"; CL = ["avoid", "follow", "overtake", "yield", "not_consider"]; dev = torch.device("cuda")
ck = torch.load(D / "best_model_optuna.pt", map_location="cpu", weights_only=False); a = ck["args"]
m = HGNNCombinedVAE(hidden_dim=a["hidden_dim"], latent_dim=a["latent_dim"], num_mp_layers=a["num_mp_layers"], edge_transformer_layers=a["edge_transformer_layers"], num_heads=a["num_heads"], dropout=0.0).to(dev)
print(m.load_state_dict(ck["model_state_dict"], strict=False)); m.eval()
def embed(path, ssub):
    ds = UnifiedGraphDataset(str(path), ssub=ssub, robot_mean=ck["robot_mean"], robot_std=ck["robot_std"]); Z, Y, G = [], [], []
    for sl in ([None] if ssub else [None]):
        for b in DataLoader(ds, batch_size=64, shuffle=False):
            b = b.to(dev)
            with torch.no_grad(): z = m.encode_nodes(b)
            keep = b.action_label != -100; Z.append(z[keep].cpu()); Y.append(b.action_label[keep].cpu()); G.append(b.batch[keep].cpu() + len(G) * 0)
    return ds, torch.cat(Z), torch.cat(Y).long()
ds, Z, Y = embed(D / "combined_v1.h5", False); print("combined nodes with labels", len(Y), np.bincount(Y.numpy(), minlength=5).tolist())
# graph index of each labelled node, to apply the released split
gi = []
off = 0
for i, b in enumerate(DataLoader(ds, batch_size=1, shuffle=False)):
    keep = (b.action_label != -100); gi += [i] * int(keep.sum())
gi = np.array(gi); sp = torch.load(D / "split_indices_final.pt", weights_only=False); tr, va = np.isin(gi, np.array(sp["train"])), np.isin(gi, np.array(sp["val"]))
print("probe train/val labelled nodes", tr.sum(), va.sum(), "train classes", np.bincount(Y[tr].numpy(), minlength=5).tolist())
_, Ze, Ye = embed(D / "social_nav_eval_combined.h5", True); ye = Ye.numpy(); print("eval people", len(ye), "classes", np.bincount(ye, minlength=5).tolist())
def f1s(y, p):
    pc = f1_score(y, p, labels=np.arange(5), average=None, zero_division=0); return dict(avoid=pc[0], follow=pc[1], not_consider=pc[4], macro3=float(pc[[0, 1, 4]].mean()), macro5=float(pc.mean()), weighted=float(f1_score(y, p, labels=np.arange(5), average="weighted", zero_division=0)))
res = {}
for balanced in (False, True):
    out = []
    for seed in range(3):
        g = torch.Generator().manual_seed(seed); lin = torch.nn.Linear(Z.shape[1], 5); torch.nn.init.normal_(lin.weight, 0, 0.01, generator=g); torch.nn.init.zeros_(lin.bias); lin = lin.to(dev)
        X, y = Z[tr].to(dev), Y[tr].to(dev); Xv, yv = Z[va].to(dev), Y[va].numpy(); cnt = torch.bincount(Y[tr], minlength=5).float(); w = (cnt.sum() / (5 * cnt.clamp(min=1))).to(dev) if balanced else None
        opt = torch.optim.Adam(lin.parameters(), lr=1e-2, weight_decay=1e-4); best, st = -1, None
        for ep in range(600):
            opt.zero_grad(); F.cross_entropy(lin(X), y, weight=w).backward(); opt.step()
            if ep % 10 == 9:
                with torch.no_grad(): v = f1s(yv, lin(Xv).argmax(1).cpu().numpy())["macro3"]
                if v > best: best, st = v, {k: x.clone() for k, x in lin.state_dict().items()}
        lin.load_state_dict(st)
        with torch.no_grad(): p = lin(Ze.to(dev)).argmax(1).cpu().numpy()
        r = f1s(ye, p); r["pred_avoid"] = int((p == 0).sum()); out.append(r)
    res["balanced" if balanced else "plain"] = {k: float(np.mean([o[k] for o in out])) for k in out[0]}; print("balanced" if balanced else "plain", {k: round(v, 3) for k, v in res["balanced" if balanced else "plain"].items()}, "| val macro3 best", round(best, 3))
print("always not_consider macro3", round(f1s(ye, np.full(len(ye), 4))["macro3"], 3), "| support avoid", int((ye == 0).sum()))
(S.parent.parent / "scand-hst/reports/stars_released_eval.json").write_text(json.dumps(res, indent=1))
