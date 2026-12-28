"""Load V5 without changing src.model or the checkpoint. Preserve AdamW state."""

import random
import torch
from src.model import Config, LM

G = 32768
T = 512
N = 100_000_000
STEPS = (N + G - 1) // G
RUN = {"A": "B2_plus-300M-fixedK2", "B": "B2_plus-300M-finishingK1to4"}
ISO = {"A": 2932, "B": 2532}
PEAK = 1e-4


def draw(branch, step):
    assert branch in RUN and 1 <= step <= STEPS
    return 2 if branch == "A" else random.Random(42 + step).randint(1, 4)


def cost(k, seq=T):
    # Same matmul + causal attention estimate as scripts/train.py.
    linear = 512 * (512 + 2 * 128) + 512 * 512 + 3 * 512 * 1536
    return 6 * ((2 + 4 * k) * (linear + seq * 512) + 16384 * 512)


def expand(model):
    old = model.depth
    assert old.shape == (2, model.config.d_model)
    model.depth = torch.nn.Parameter(torch.cat([old.detach(), torch.zeros_like(old)]))


def build(state, branch, device):
    model = LM(Config(**state["signature"]["config"]))
    model.load_state_dict(state["model"], strict=True)
    if branch == "B":
        expand(model)
    model.to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=PEAK, betas=(0.9, 0.95), weight_decay=0.1
    )
    opt.load_state_dict(state["optimizer"])
    if branch == "B":
        buf = opt.state[model.depth]
        for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            if name in buf:
                v = buf[name]
                assert v.shape == model.depth[:2].shape
                buf[name] = torch.cat([v, torch.zeros_like(v)])
    for group in opt.param_groups:
        group["initial_lr"] = PEAK
    return model, opt


def verify_budget():
    budgets = {b: sum(cost(draw(b, s)) * G for s in range(1, ISO[b] + 1)) for b in RUN}
    assert budgets["A"] == budgets["B"] == 23724918306766848
    return budgets["A"]
