"""Shared, pointwise continuation gate. No token, time, or loop index input."""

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

A = OUT.parent / "A"
CKPT = OUT / "checkpoints"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def body(seed, device):
    path = A / f"VariableLooped-{seed}.pt"
    records = json.loads((A / "metrics.json").read_text())["VariableLooped"]
    expected = next(r for r in records if r["seed"] == seed)
    assert digest(path) == expected["checkpoint_sha256"]
    return sr.restore(path, device).requires_grad_(False).eval()


class Gate(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(64), nn.Linear(64, width), nn.GELU(), nn.Linear(width, 1)
        )
        nn.init.constant_(self.net[-1].bias, 1.0)

    def forward(self, h):
        return self.net(h).squeeze(-1)


def rollout(model, x, gate, threshold=0.0, temperature=None, trace=None):
    base = model.embed(x)
    h = model.step(base, base, 0)
    live = torch.ones_like(x, dtype=h.dtype)
    counts = live
    for i in range(1, 4):
        score = gate(h)
        hard = (score >= threshold).to(h.dtype)
        if temperature is not None:
            soft = torch.sigmoid((score - threshold) / temperature)
            hard = hard + (soft - soft.detach())
        live = live * hard
        counts = counts + live
        if trace is not None:
            trace.append((h, score, live))
        candidate = model.step(base, h, i)
        if temperature is None:
            h = torch.where(live.bool().unsqueeze(-1), candidate, h)
        else:
            h = torch.lerp(h, candidate, live.unsqueeze(-1))
    return model.head(model.readout(h))[:, -1], counts


def objective(logits, answer, counts, cost):
    return F.cross_entropy(logits, answer) + cost * counts.mean()


def load(path, device="cpu"):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = body(saved["seed"], device)
    assert saved["body_sha256"] == digest(A / f"VariableLooped-{saved['seed']}.pt")
    gate = Gate(**saved["config"])
    gate.load_state_dict(saved["weights"])
    return model, gate.to(device).eval(), saved["threshold"]
