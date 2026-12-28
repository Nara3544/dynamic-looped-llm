"""Alternative gate training using sampled, irreversible halting paths."""

import json
import math

import numpy as np
import torch
from torch.nn import functional as F

from phase23_content_depth.fit import validate
from phase23_content_depth.model import load, prior, save
from phase23_content_depth.tasks import HERE, SEEDS, splits

STEPS = 1800
GROUP = 8
BATCH = 64
RECIPES = [(0.004, 0.18), (0.005, 0.45)]


def sample(model, gate, x, y, cost):
    # A common input for every group of independent draws. Costs and rewards
    # are computed on complete sampled paths, never fed back as gate inputs.
    x = x.repeat_interleave(GROUP, 0)
    y = y.repeat_interleave(GROUP, 0)
    base = model.embed(x)
    h = model.step(base, base, 0)
    live = torch.ones_like(x, dtype=torch.float)
    k = live
    logprob = 0.0
    for step in range(1, 4):
        score = gate(h)
        draw = (torch.rand_like(score) < score.detach().sigmoid()).float()
        logprob = logprob + (live * F.logsigmoid((2 * draw - 1) * score)).sum(1)
        live = live * draw
        k = k + live
        h = torch.where(live.bool().unsqueeze(-1), model.step(base, h, step), h)
    logits = model.head(model.readout(h))[:, -1]
    loss = F.cross_entropy(logits, y, reduction="none") + cost * k.mean(1)
    group = loss.reshape(-1, GROUP)
    advantage = (group - group.mean(1, keepdim=True)) * GROUP / (GROUP - 1)
    return (advantage.detach().flatten() * logprob).mean()


def fit_policy(seed, train, val):
    torch.manual_seed(seed)
    path = HERE / f"body-{seed}.pt"
    model = load(path)
    x, y = [torch.from_numpy(z).to("mps") for z in (train[0], train[1][:, -1].copy())]
    valid = (torch.from_numpy(val[0]).to("mps"), *val[1:])
    history = []
    for lr, cost in RECIPES:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        gate = prior.Gate().to("mps")
        opt = torch.optim.AdamW(gate.parameters(), lr=lr, foreach=True)
        rows = torch.from_numpy(rng.integers(0, len(x), (STEPS, BATCH))).to("mps")
        for step in range(1, STEPS + 1):
            ix = rows[step - 1]
            opt.param_groups[0]["lr"] = lr * (
                0.1 + 0.45 * (1 + math.cos(math.pi * step / STEPS))
            )
            loss = sample(model, gate, x[ix], y[ix], cost * min(1.0, step / 600))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
            opt.step()
            if step % 300 == 0:
                name = f"policy-{seed}-{cost}-{step}.pt"
                save(gate, HERE / name)
                for tau in [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]:
                    row = dict(
                        file=name,
                        lr=lr,
                        cost=cost,
                        step=step,
                        **validate(model, gate, valid, tau),
                    )
                    history.append(row)
                    if tau == 0:
                        print(seed, step, cost, row, flush=True)
    (HERE / f"policy-{seed}.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(2)
    data = splits()
    for seed in SEEDS:
        fit_policy(seed, data["train"], data["val"])
