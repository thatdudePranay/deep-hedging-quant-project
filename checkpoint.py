"""Save and load trained hedging networks together with the settings they need.

A policy is only valid with the exact settings it was trained with (s_scale,
use_prev, out_scale, ...), so the config dict is stored inside the checkpoint.
Only plain Python types go in the config (floats, ints, strings, lists), which
lets torch.load(weights_only=True) read it back safely.
"""
import os
import torch

import benchmarks as bm
from model import Policy
from features import nn_policy, ntb_policy


def save_checkpoint(path, model, config, loss_fn=None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": config,
            "loss_state": loss_fn.state_dict() if loss_fn is not None else None,
        },
        path,
    )


def load_checkpoint(path):
    """Returns {"policy": callable, "model": nn.Module, "config": dict}."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ck["config"]
    model = Policy(cfg["d_in"], cfg["m_out"], tuple(cfg["hidden"]))
    model.load_state_dict(ck["state_dict"])
    model.eval()

    if cfg["kind"] == "ntb":
        policy = ntb_policy(model, cfg["K"], cfg["T"], cfg["sigma"], cfg["s_scale"])
    else:
        out_scale = cfg["out_scale"]
        if isinstance(out_scale, (list, tuple)):
            out_scale = torch.tensor(out_scale)
        policy = nn_policy(
            model, cfg["K"], cfg["T"],
            use_prev=cfg["use_prev"], s_scale=cfg["s_scale"],
            use_var=cfg["use_var"], v_scale=cfg["v_scale"], out_scale=out_scale,
        )
    return {"policy": policy, "model": model, "config": cfg}


def standard_policies(ck, ww_gamma=1.0):
    """The strategies compared in the demo, all for the checkpoint's market/cost settings."""
    cfg = ck["config"]
    K, sigma, c = cfg["K"], cfg["sigma"], cfg["c"]
    return {
        "No hedge": bm.constant_policy(0.0),
        "BS delta": bm.bs_delta_policy(K, sigma),
        "Whalley-Wilmott": bm.ww_band_policy(K, sigma, c, ww_gamma),
        "Deep hedge": ck["policy"],
    }
