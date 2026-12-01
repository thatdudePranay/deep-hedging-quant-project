"""Evaluate every checkpoint over several seeds and save results/sweep.json for the demo.

    python precompute_sweep.py --seeds 5 --paths 100000

Each seed uses ONE set of simulated paths for all strategies (common random numbers).
Two metrics are stored: CVaR95 of the loss, and the entropic risk the networks were
trained on. Evaluate on the metric a network was trained for before claiming it wins.
"""
import argparse
import glob
import json
import os

import torch

import benchmarks as bm
from checkpoint import load_checkpoint, standard_policies
from market.simulators import simulate_gbm
from objectives import EntropicLoss, empirical_cvar

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt_dir", default="checkpoints")
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--paths", type=int, default=100_000)
ap.add_argument("--out", default="results/sweep.json")
a = ap.parse_args()

results = {}
with torch.no_grad():
    for path in sorted(glob.glob(os.path.join(a.ckpt_dir, "*.pt"))):
        ck = load_checkpoint(path)
        cfg = ck["config"]
        c, K, T = cfg["c"], cfg["K"], cfg["T"]
        ent = EntropicLoss(cfg["lam"])
        policies = standard_policies(ck)
        per = {name: {"cvar95": [], "entropic": []} for name in policies}
        for seed in range(a.seeds):
            torch.manual_seed(1000 + seed) 
            sim = simulate_gbm(a.paths, sigma=cfg["sigma"])
            S, V = sim["S"][:, :, 0], sim["V"]
            for name, pol in policies.items():
                pnl = bm.hedge_pnl(S, pol, K, T, c=c, V=V)
                per[name]["cvar95"].append(empirical_cvar(pnl, 0.95).item())
                per[name]["entropic"].append(ent(pnl).item())
        results[str(c)] = per
        print(f"c={c}: " + ", ".join(f"{n} {sum(v['entropic']) / len(v['entropic']):.3f}" for n, v in per.items()))

os.makedirs(os.path.dirname(a.out), exist_ok=True)
with open(a.out, "w") as f:
    json.dump({"metrics": results}, f, indent=1)
print("saved", a.out)
