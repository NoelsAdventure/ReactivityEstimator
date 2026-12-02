"""Parity fixture, PyTorch side: STARS UnifiedGNNDecoder + SNSB compute_loss with seeded random weights on a real batch. Writes parity_fixture.npz."""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(_SELF.parents[1])); sys.path.insert(0, str(_SELF.parents[3] / "stars/src"))
import stars_run as S
from common import OUT, load_store, split_indices
from models import unified_gnn_vae_v1 as U

torch.manual_seed(7)
store = load_store(); idx = split_indices(store)["dev"][:6]
d = S.make_batch(store, idx, "cpu")
dec = U.UnifiedGNNDecoder(latent_dim=128, hidden_dim=256, snsb_timesteps=20)
n = d.n_people.numpy(); tot = int(n.sum())
z = {"robot": torch.randn(len(idx), 128), "bystander": torch.randn(tot, 128)}
mu = {k: v * 0.7 for k, v in z.items()}; lv = {k: torch.randn_like(v) * 0.3 for k, v in z.items()}
_, recons = dec(z, d)
total, rec, kl = S.loss_fn(recons, d, mu, lv, 0.1)
per = {t[0] + "_" + t[2]: torch.nn.functional.mse_loss(recons[t], d[t].edge_attr).item() for t in S.ET}
sd = {k: v.numpy() for k, v in dec.state_dict().items()}
np.savez(OUT / "parity_fixture.npz", idx=idx, n=n, z_robot=z["robot"].numpy(), z_by=z["bystander"].numpy(), mu_robot=mu["robot"].numpy(), mu_by=mu["bystander"].numpy(),
         lv_robot=lv["robot"].numpy(), lv_by=lv["bystander"].numpy(), total=total.item(), rec=rec.item(), kl=kl.item(),
         per_r_b=per["robot_bystander"], per_b_r=per["bystander_robot"], per_b_b=per["bystander_bystander"],
         **{"w_" + k.replace(".", "_"): v for k, v in sd.items()})
print("torch total/rec/kl", total.item(), rec.item(), kl.item(), per)
