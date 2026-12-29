"""Six decoder blocks with either recurrent or feed-forward execution."""

from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class Config:
    d_model: int = 1024
    n_heads: int = 16
    n_kv_heads: int = 4
    d_ff: int = 3584
    vocab_size: int = 16384
    max_k: int = 4


def rotate(z, rope):
    cos, sin = rope
    a, r = z.float().chunk(2, -1)
    return torch.cat((a * cos - r * sin, a * sin + r * cos), -1).to(z.dtype)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c.d_model
        self.h, self.k, self.s = c.n_heads, c.n_kv_heads, d // c.n_heads
        if d % self.h or self.h % self.k or self.s % 2:
            raise ValueError("Invalid GQA dimensions")
        self.pre = nn.RMSNorm(d, eps=1e-6)
        self.mid = nn.RMSNorm(d, eps=1e-6)
        self.qkv = nn.Linear(d, (self.h + 2 * self.k) * self.s, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, 2 * c.d_ff, bias=False)
        self.down = nn.Linear(c.d_ff, d, bias=False)

    def forward(self, x, rope):
        b, t, _d = x.shape
        q, k, v = (
            self.qkv(self.pre(x))
            .view(b, t, -1, self.s)
            .transpose(1, 2)
            .split([self.h, self.k, self.k], dim=1)
        )
        q, k = rotate(q, rope), rotate(k, rope)
        k, v = (z.repeat_interleave(self.h // self.k, dim=1) for z in (k, v))
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.finish(x, att)

    def finish(self, x, att):
        x = x + self.out(att.transpose(1, 2).reshape_as(x))
        a, b = self.up(self.mid(x)).chunk(2, -1)
        return x + self.down(F.silu(a) * b)


class DecoderLM(nn.Module):
    def __init__(self, c=Config(), grad_checkpoint=False, extra_ff=(0,) * 6):
        super().__init__()
        self.config, self.grad_checkpoint = c, grad_checkpoint
        d = c.d_model
        self.embed = nn.Embedding(c.vocab_size, d)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.blocks = nn.ModuleList(
            Block(replace(c, d_ff=c.d_ff + extra)) for extra in extra_ff
        )
        self.final = nn.RMSNorm(d, eps=1e-6)
        s = d // c.n_heads
        self.register_buffer(
            "freq", 10000 ** (-torch.arange(0, s, 2).float() / s), persistent=False
        )

    def _run(self, block, h, rope):
        if self.grad_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(
                block, h, rope, use_reentrant=False, preserve_rng_state=False
            )
        return block(h, rope)

    def rope(self, ids):
        angle = torch.outer(
            torch.arange(ids.size(1), device=ids.device).float(), self.freq
        )
        return angle.cos(), angle.sin()

    def head(self, h, rope):
        return F.linear(
            self.final(self._run(self.blocks[-1], h, rope)), self.embed.weight
        )

    def forward(self, ids, targets=None, k=None):
        for h, rope in self.states(ids, k):
            pass
        logits = self.head(h, rope)
        if targets is None:
            return logits
        return F.cross_entropy(
            logits.flatten(0, 1), targets.flatten(), reduction="sum"
        ) / targets.ne(-100).sum().clamp_min(1)


class DenseLM(DecoderLM):
    """Spend the recurrence parameter budget on active SwiGLU channels."""

    def __init__(self, c=Config(), grad_checkpoint=False):
        # At width 1024 add 704 channels across the six FFNs, aligned to 32.
        edge, middle = 3 * c.d_model // 32, c.d_model // 8
        super().__init__(
            c, grad_checkpoint, (edge, middle, middle, middle, middle, edge)
        )

    def states(self, ids, k):
        if k not in (None, 1):
            raise ValueError("Dense has exactly one pass")
        rope = self.rope(ids)
        h = self.embed(ids)
        for block in self.blocks[:-1]:
            h = self._run(block, h, rope)
        yield h, rope


class LoopedLM(DecoderLM):
    def __init__(self, c=Config(), grad_checkpoint=False):
        super().__init__(c, grad_checkpoint)
        d = c.d_model
        self.depth = nn.Parameter(torch.randn(c.max_k, d) * 0.02)
        self.inject = nn.Linear(2 * d, d, bias=False)
        with torch.no_grad():
            nn.init.eye_(self.inject.weight[:, :d])
            self.inject.weight[:, d:].zero_()
        # First two passes are always fully active. New residuals start at zero.
        self.alpha = nn.Parameter(torch.zeros(c.max_k - 2))
        self.gate = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, 1)
        )
        self.gate.requires_grad_(False)

    def states(self, ids, k):
        k = 2 if k is None else k
        if not 1 <= k <= self.config.max_k:
            raise ValueError("K out of range")
        rope = self.rope(ids)
        h = base = self._run(self.blocks[0], self.embed(ids), rope)
        for i in range(k):
            old = h
            if i:
                h = self.inject(torch.cat((h, base), -1))
            h = h + self.depth[i]
            for j in range(1, 5):
                h = self._run(self.blocks[j], h, rope)
            if i >= 2:
                h = old + self.alpha[i - 2] * (h - old)
            yield h, rope

    def distill_loss(self, ids):
        """Enable gate.requires_grad_(True) before constructing its optimizer."""
        with torch.no_grad():
            h, rope = next(self.states(ids, 1))
            lp = self.head(h, rope).float().log_softmax(-1)
            entropy = -(lp.exp() * lp).sum(-1)
        return F.mse_loss(self.gate(h).squeeze(-1).float(), entropy)

    def first_pass(self, ids):
        rope = self.rope(ids)
        base = self.blocks[0](self.embed(ids), rope)
        h = base + self.depth[0]
        for block in self.blocks[1:5]:
            h = block(h, rope)
        return base, h, rope

    def gate_scores(self, h):
        with torch.autocast(h.device.type, enabled=False):
            return self.gate(h.to(self.gate[0].weight.dtype)).squeeze(-1).float()

    def routed_head(self, base, h, rope, active):
        """Full-sequence reference. Halted states supply KV at every block."""
        keep = active.unsqueeze(-1)
        deep = self.inject(torch.cat((h, base), -1)) + self.depth[1]
        for block in self.blocks[1:5]:
            deep = block(torch.where(keep, deep, h), rope)
        return self.head(torch.where(keep, deep, h), rope)

    @torch.no_grad()
    def gated(self, ids, threshold):
        base, h, rope = self.first_pass(ids)
        active = self.gate_scores(h) > threshold
        logits = (
            self.routed_head(base, h, rope, active)
            if active.any()
            else self.head(h, rope)
        )
        return logits, 1 + active.long()


MODELS = {"looped": LoopedLM, "dense": DenseLM}
