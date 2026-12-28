"""Improve a local policy with single-token interventions on *train*.
Every position and every alternative K receives the same cost coefficient.
"""

import json

import numpy as np
import torch
from torch.nn import functional as F

from phase23_content_depth.controls import apply_plan
from phase23_content_depth.fit import validate
from phase23_content_depth.model import load, prior, save
from phase23_content_depth.tasks import HERE, SEEDS, T, splits

STEPS = 1200
BATCH = 64


def alternatives(k):
    ids = torch.arange(T, device=k.device)
    options = torch.arange(1, 5, device=k.device)
    # Three alternatives per position, plus the unmodified plan (shared).
    other = (k[:, :, None] + options[:3] - 1) % 4 + 1
    changed = torch.where(
        (ids[:, None] == ids)[None, :, None, :],
        other[:, :, :, None],
        k[:, None, None, :],
    )
    return torch.cat([k[:, None, :], changed.flatten(1, 2)], 1), other


@torch.no_grad()
def action_values(model, x, y, k, cost):
    plans, other = alternatives(k)
    z = apply_plan(model, x.repeat_interleave(plans.size(1), 0), plans.flatten(0, 1))[
        :, -1
    ]
    ce = F.cross_entropy(z, y.repeat_interleave(plans.size(1)), reduction="none").view(
        len(x), -1
    )
    ce = torch.cat([ce[:, :1, None].expand(-1, T, 1), ce[:, 1:].view(len(x), T, 3)], 2)
    indices = torch.cat([k[:, :, None], other], 2) - 1
    return (
        torch.zeros_like(ce).scatter_(2, indices, ce)
        + cost * torch.arange(1, 5, device=x.device) / T
    )


def objective(model, gate, x, y, cost, jitter):
    trace = []
    with torch.no_grad():
        _, k = prior.rollout(model, x, gate, threshold=jitter, trace=trace)
        q = action_values(model, x, y, k.long(), cost)
    # At each visited decision, estimate the marginal loss of halting now
    # vs the best longer path. No targets derived from a position or opcode.
    loss = 0.0
    for i, (h, _, _) in enumerate(trace):
        delta = q[:, :, i] - q[:, :, i + 1 :].amin(-1)
        score = gate(h)
        term = F.softplus(-score) * delta.relu() + F.softplus(score) * (-delta).relu()
        loss = loss + (term * (k >= i + 1)).mean()
    return loss


def fit(seed, train, val):
    model = load(HERE / f"body-{seed}.pt")
    x, y = [torch.from_numpy(z).to("mps") for z in (train[0], train[1][:, -1].copy())]
    valid = (torch.from_numpy(val[0]).to("mps"), *val[1:])
    history = []
    for cost in (0.12, 0.55):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        gate = prior.Gate().to("mps")
        opt = torch.optim.AdamW(gate.parameters(), lr=0.004, foreach=True)
        rows = torch.from_numpy(rng.integers(0, len(x), (STEPS, BATCH))).to("mps")
        for step in range(1, STEPS + 1):
            t = step / STEPS
            opt.param_groups[0]["lr"] = 0.004 * (1 - 0.9 * t)
            ix = rows[step - 1]
            jitter = torch.randn((BATCH, T), device="mps") * (1.5 - t)
            loss = objective(model, gate, x[ix], y[ix], cost, jitter)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
            opt.step()
            if step % 300 == 0:
                name = f"marginal-{seed}-{cost}-{step}.pt"
                save(gate, HERE / name)
                for tau in [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]:
                    row = dict(
                        file=name,
                        lr=0.004,
                        cost=cost,
                        step=step,
                        **validate(model, gate, valid, tau),
                    )
                    history.append(row)
                    if tau == 0.0:
                        print(seed, step, cost, row, flush=True)
    (HERE / f"marginal-{seed}.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(2)
    data = splits()
    for seed in SEEDS:
        fit(seed, data["train"], data["val"])
