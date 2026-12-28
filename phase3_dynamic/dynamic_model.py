"""Causal adaptive B2/B4 models. Run from the project root or this directory."""

import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.model import LM, Config, norm


@dataclass
class AdaptiveConfig(Config):
    use_depth_emb: bool = True
    use_input_injection: bool = True
    mode: str = "ponder"
    ponder_weight: float = 0.01
    target_loops: float = 1.5
    budget_weight: float = 1.0
    tau: float = 0.5


def sparse_block(block, x, rope, active):
    """Only live positions query attention and run the MLP. Keep full prefix KV."""
    result = x.clone()
    h, k, s = block.h, block.k, block.s
    qw, kvw = block.qkv.weight.split([h * s, 2 * k * s])

    def rotate(z, cos, sin):
        a, b = z.float().chunk(2, -1)
        return torch.cat([a * cos - b * sin, b * cos + a * sin], -1).to(z.dtype)

    cos, sin = rope
    positions = torch.arange(x.size(1), device=x.device)
    for row, mask in enumerate(active):
        idx = mask.nonzero().flatten()
        if not idx.numel():
            continue
        z = block.pre(x[row])
        q = F.linear(z[idx], qw).view(-1, h, s).transpose(0, 1)
        key, v = F.linear(z, kvw).view(-1, 2 * k, s).transpose(0, 1).chunk(2, 0)
        q = rotate(block.qn(q), cos[idx], sin[idx])
        key = rotate(block.kn(key), cos, sin)
        a = F.scaled_dot_product_attention(
            q,
            key.repeat_interleave(h // k, 0),
            v.repeat_interleave(h // k, 0),
            attn_mask=positions <= idx[:, None],
        )
        live = x[row, idx] + block.out(a.transpose(0, 1).reshape(len(idx), -1))
        gate, value = block.up(block.mid(live)).chunk(2, -1)
        result[row, idx] = live + block.down(F.silu(gate) * value)
    return result


class DynamicLM(LM):
    def __init__(self, c):
        super().__init__(c)
        if not self.loops or c.mode not in ("ponder", "budget"):
            raise ValueError("Use B2/B4 and ponder/budget")
        if not 0 <= c.tau <= 1 or not 1 <= c.target_loops <= self.loops:
            raise ValueError("Invalid threshold or loop target")
        self.router = nn.Sequential(
            norm(c.d_model), nn.Linear(c.d_model, 1, bias=False)
        )

    def forward(self, ids, targets=None, *, hard=None, sparse=True):
        c = self.config
        hard = not self.training if hard is None else hard
        angle = torch.outer(
            torch.arange(ids.size(1), device=ids.device).float(), self.freq
        )
        rope = angle.cos(), angle.sin()
        x = base = self.blocks[0](self.embed(ids), rope)
        live = torch.ones_like(ids, dtype=torch.bool)
        survival = torch.ones_like(ids, dtype=torch.float32)
        counts = torch.zeros_like(ids)
        mixed = 0
        probs = []
        for i in range(self.loops):
            if hard and not live.any():
                break
            prev = x
            if self.gate is not None:
                x = x + self.gate * base
            if self.depth is not None:
                x = x + self.depth[i]
            if hard:
                x = torch.where(live[..., None], x, prev)
            for block in self.blocks[1:-1]:
                if hard and sparse and i:
                    x = sparse_block(block, x, rope, live)
                else:
                    x = block(x, rope)
                    if hard:
                        x = torch.where(live[..., None], x, prev)
            p = (
                self.router(x).squeeze(-1).float().sigmoid()
                if i + 1 < self.loops
                else torch.zeros_like(survival)
            )
            if hard:
                counts = counts + live.long()
                probs.append(p * live)
                live = live & (p >= c.tau)
            else:
                probs.append(p)
                counts = counts + survival
                mixed = mixed + (survival * (1 - p))[..., None].to(x.dtype) * x
                survival = survival * p
        probs.extend([torch.zeros_like(survival)] * (self.loops - len(probs)))
        logits = self.head(self.blocks[-1](x if hard else mixed, rope))
        mean = counts.float().mean()
        cost = (
            c.ponder_weight * mean
            if c.mode == "ponder"
            else c.budget_weight * (mean - c.target_loops).square()
        )
        out = {
            "logits": logits,
            "loops": counts,
            "mean_loops": mean,
            "continuation": torch.stack(probs, -1),
            "cost": cost,
        }
        if targets is not None:
            ce = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
            out.update(ce=ce, loss=ce + cost)
        return out


def trace(tokens, out, row=0):
    return [
        {"position": i, "token": t, "loops": n}
        for i, (t, n) in enumerate(zip(tokens, out["loops"][row].tolist(), strict=True))
    ]
