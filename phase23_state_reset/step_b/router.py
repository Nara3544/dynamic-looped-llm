"""Causal per-token halting on the frozen Step A model."""

import hashlib
import json
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
import state_reset as sr

A = sr.HERE / "A"
STEPS = 450
BATCH = 256
WINDOW = 8


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def body(seed, device):
    path = A / f"VariableLooped-{seed}.pt"
    records = json.loads((A / "metrics.json").read_text())["VariableLooped"]
    expected = next(row for row in records if row["seed"] == seed)
    assert digest(path) == expected["checkpoint_sha256"]
    return sr.restore(path, device).requires_grad_(False).eval()


def data():
    splits = sr.splits()
    assert sr.audit(splits) == json.loads((A / "data.json").read_text())
    return splits


class Gate(nn.Module):
    """One shared temporal filter over a left-padded sequence. No position IDs."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 8), nn.GELU())
        self.net = nn.Sequential(nn.Linear(WINDOW * 8, 16), nn.GELU(), nn.Linear(16, 1))

    def forward(self, h):
        z = F.pad(self.proj(h), (0, 0, WINDOW - 1, 0))
        return self.net(z.unfold(1, WINDOW, 1).flatten(2)).squeeze(-1)


def make_router(device):
    return nn.ModuleList([Gate() for _ in range(3)]).to(device)


@torch.no_grad()
def rollout(m, x, *, router=None, tau=None, schedule=None, log=None):
    """Stopped keys remain visible, but their recurrent state can never advance."""
    if (schedule is None) == (router is None):
        raise ValueError("Choose exactly one policy")
    h = base = m.embed(x)
    active = torch.ones_like(x, dtype=torch.bool)
    counts = torch.zeros_like(x, dtype=torch.int32)
    for i in range(4):
        h = torch.where(active.unsqueeze(-1), m.step(base, h, i), h)
        counts += active.int()
        if i < 3:
            if schedule is None:
                score = router[i](h).sigmoid()
                active = active & (
                    score >= (tau[i] if isinstance(tau, (list, tuple)) else tau)
                )
                if log is not None:
                    log.append((h, score, active))
            else:
                active = schedule > i + 1
    return m.head(m.readout(h))[:, -1], counts


def targets(m, h, states):
    # Focus imitation on the two positions identified in validation interventions.
    # Only prefix-state supervision from train. No SET location, depth, or exit lookahead.
    prob = m.head(h).softmax(-1).gather(2, states.unsqueeze(-1)).squeeze(-1)
    label = torch.zeros_like(prob)
    label[:, 6:8] = (prob[:, 6:8] < 0.999).float()
    return label


def fit(m, train, seed, steps=STEPS):
    torch.manual_seed(seed)
    device = next(m.parameters()).device
    router = make_router(device)
    x, states = [torch.from_numpy(a).to(device) for a in train[:2]]
    h = base = m.embed(x)
    active = torch.ones_like(x, dtype=torch.bool)
    for i, gate in enumerate(router):
        h = torch.cat(
            [
                torch.where(live.unsqueeze(-1), m.step(b, z, i), z)
                for b, z, live in zip(base.split(512), h.split(512), active.split(512))
            ]
        )
        y = targets(m, h, states)
        opt = torch.optim.AdamW(gate.parameters(), lr=0.008, foreach=True)
        rows = torch.randint(len(x), (steps, BATCH), device=device)
        for j, ix in enumerate(rows):
            if j == int(0.8 * steps):
                opt.param_groups[0]["lr"] = 0.002
            pred = gate(h[ix])
            loss = F.binary_cross_entropy_with_logits(pred, y[ix], reduction="none")
            loss = (loss * active[ix].float()).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            gate.eval()
            active = active & (
                torch.cat([gate(z) for z in h.split(512)]).sigmoid() >= 0.05
            )
        print(
            seed,
            i + 1,
            "loss",
            loss.item(),
            "live",
            active.float().mean(0).tolist(),
            flush=True,
        )
    return router.eval()


@torch.no_grad()
def predict(m, x, *, router=None, tau=None, schedule=None):
    device = next(m.parameters()).device
    guesses, costs = [], []
    for start in range(0, len(x), 256):
        sl = slice(start, start + 256)
        sx = torch.from_numpy(x[sl]).to(device)
        k = None if schedule is None else torch.as_tensor(schedule[sl], device=device)
        logits, counts = rollout(m, sx, router=router, tau=tau, schedule=k)
        guesses.append(logits.argmax(-1))
        costs.append(counts)
    return tuple(torch.cat(a).cpu().numpy() for a in (guesses, costs))


if __name__ == "__main__":
    torch.set_num_threads(2)
    splits = data()
    for seed in sr.SEEDS:
        m = body(seed, "mps")
        net = fit(m, splits["train"], seed)
        torch.save(net.cpu().state_dict(), OUT / f"router-{seed}.pt")
        net.to("mps")
        x, y, d = splits["val"]
        for tau in (0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.8):
            pred, k = predict(m, x, router=net, tau=tau)
            print(
                seed,
                tau,
                *(
                    round(100 * (pred[d == i] == y[d == i, -1]).mean(), 3)
                    for i in range(1, 5)
                ),
                k.mean(),
                k.mean(0).round(3),
                flush=True,
            )
