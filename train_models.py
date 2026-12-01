"""Train one deep hedger per transaction-cost level (GBM, entropic risk) and save checkpoints.

    python train_models.py --steps 300 --costs 0 0.001          # quick smoke test
    python train_models.py --costs 0 0.001 0.005 0.01 --steps 3000

Settings follow the M2 experiment (MLP with previous position as a feature, entropic risk).
NOTE: --steps is the number of GRADIENT steps; the market always has 30 daily dates.
"""
import argparse
import math

import torch

from model import Policy
from objectives import EntropicLoss
from train import train
from checkpoint import save_checkpoint

ap = argparse.ArgumentParser()
ap.add_argument("--costs", type=float, nargs="+", default=[0.0, 0.001, 0.005, 0.01])
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--batch", type=int, default=5000)
ap.add_argument("--lam", type=float, default=1.0)
ap.add_argument("--sigma", type=float, default=0.2)
ap.add_argument("--K", type=float, default=100.0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="checkpoints")
a = ap.parse_args()

N_MKT = 30
T = N_MKT / 365
s_scale = a.sigma * math.sqrt(T)
hidden = [64, 64]

for c in a.costs:
    torch.manual_seed(a.seed)
    model = Policy(3, 1, tuple(hidden))          # theseei are the features: log-moneyness, time left, previous position
    loss_fn = EntropicLoss(a.lam)
    print(f"\n=== training c={c} ===")
    res = train(
        model, a.K, T, loss_fn=loss_fn, c=c, use_prev=True, s_scale=s_scale,
        sim_kwargs={"sigma": a.sigma}, n_steps=a.steps, B=a.batch, print_every=max(1, a.steps // 10),
    )
    config = {
        "kind": "mlp", "market": "gbm", "risk": "entropic", "lam": a.lam,
        "K": a.K, "T": T, "n_mkt_steps": N_MKT, "sigma": a.sigma, "c": c,
        "d_in": 3, "m_out": 1, "hidden": hidden,
        "use_prev": True, "s_scale": s_scale, "use_var": False, "v_scale": 0.04, "out_scale": 1.0,
        "train_steps": a.steps, "batch": a.batch, "seed": a.seed,
    }
    save_checkpoint(f"{a.out}/gbm_c{c:g}.pt", res["model"], config, loss_fn)
    print(f"saved {a.out}/gbm_c{c:g}.pt   final loss {res['losses'][-1]:.4f}")
