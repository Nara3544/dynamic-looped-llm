"""Cross-entropy method: sample whole causal trajectories and imitate elites."""

import json

import numpy as np
import torch
from torch.nn import functional as F

from phase23_content_depth.fit import validate
from phase23_content_depth.model import load, prior, save
from phase23_content_depth.tasks import HERE, SEEDS, T, splits

STEPS = 1500
BATCH = 48
GROUP = 24


def elite_loss(model, gate, x, y, cost):
    b = len(x)
    x = x.repeat_interleave(GROUP, 0)
    base = model.embed(x)
    h = model.step(base, base, 0)
    k = torch.ones_like(x, dtype=torch.float32)
    live = k
    nll = 0.0
    for i in range(1, 4):
        score = gate(h)
        # Include one greedy path. Occasionally explore even a saturated gate.
        p = 0.06 + 0.88 * torch.sigmoid(score.detach())
        u = torch.rand((b, GROUP, T), device=x.device)
        u[:, 0, :] = 0.5
        action = (u.flatten(0, 1) < p).float()
        nll = nll + (live * F.softplus(score * (1 - 2 * action))).mean(1)
        live = live * action
        k = k + live
        h = torch.where(live.bool().unsqueeze(-1), model.step(base, h, i), h)
    z = model.head(model.readout(h))[:, -1]
    loss = F.cross_entropy(
        z, y.repeat_interleave(GROUP), reduction="none"
    ) + cost * k.mean(1)
    winner = loss.view(b, GROUP).argmin(1, keepdim=True)
    return nll.view(b, GROUP).gather(1, winner).mean()


def fit(seed, train, val):
    model = load(HERE / f"body-{seed}.pt")
    x, y = [torch.from_numpy(z).to("mps") for z in (train[0], train[1][:, -1].copy())]
    valid = (torch.from_numpy(val[0]).to("mps"), *val[1:])
    history = []
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gate = prior.Gate().to("mps")
    opt = torch.optim.AdamW(gate.parameters(), lr=0.005, foreach=True)
    rows = torch.from_numpy(rng.integers(0, len(x), (STEPS, BATCH))).to("mps")
    for step in range(1, STEPS + 1):
        t = step / STEPS
        opt.param_groups[0]["lr"] = 0.005 * (1 - 0.9 * t)
        ix = rows[step - 1]
        loss = elite_loss(model, gate, x[ix], y[ix], 0.3)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
        opt.step()
        if step % 300 == 0:
            name = f"search-{seed}-{step}.pt"
            save(gate, HERE / name)
            for tau in [-4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0]:
                row = dict(
                    file=name,
                    lr=0.005,
                    cost=0.3,
                    step=step,
                    **validate(model, gate, valid, tau),
                )
                history.append(row)
                if tau == 0.0:
                    print(seed, step, row, flush=True)
    (HERE / f"search-{seed}.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(2)
    data = splits()
    for seed in SEEDS:
        fit(seed, data["train"], data["val"])
