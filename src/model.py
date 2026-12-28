from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

# unique blocks, recurrent passes (zero for dense)
LAYOUT = {"A": (10, 0), "B2": (6, 2), "A-small": (6, 0), "B4": (4, 4)}


@dataclass
class Config:
    variant: str = "B2"
    d_model: int = 512
    n_heads: int = 8
    n_kv_heads: int = 2
    d_ff: int = 1536
    vocab_size: int = 16384
    use_qk_norm: bool = False
    use_input_injection: bool = False
    use_depth_emb: bool = False


def norm(n):
    return nn.RMSNorm(n, eps=1e-6)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c.d_model
        self.h, self.k, self.s = c.n_heads, c.n_kv_heads, d // c.n_heads
        assert d % self.h == self.h % self.k == self.s % 2 == 0
        self.pre, self.mid = norm(d), norm(d)
        self.qkv = nn.Linear(d, (self.h + 2 * self.k) * self.s, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, 2 * c.d_ff, bias=False)
        self.down = nn.Linear(c.d_ff, d, bias=False)
        self.qn = norm(self.s) if c.use_qk_norm else nn.Identity()
        self.kn = norm(self.s) if c.use_qk_norm else nn.Identity()

    def forward(self, x, rope):
        b, t, d = x.shape
        q, k, v = (
            self.qkv(self.pre(x))
            .view(b, t, -1, self.s)
            .transpose(1, 2)
            .split([self.h, self.k, self.k], dim=1)
        )
        cos, sin = rope

        def rotate(z):
            a, r = z.float().chunk(2, dim=-1)
            return torch.cat((a * cos - r * sin, r * cos + a * sin), -1).to(v.dtype)

        q, k = rotate(self.qn(q)), rotate(self.kn(k))
        # Compatible with SDPA builds without enable_gqa.
        k, v = [z.repeat_interleave(self.h // self.k, dim=1) for z in (k, v)]
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        x = x + self.out(a.transpose(1, 2).reshape(b, t, d))
        gate, value = self.up(self.mid(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * value)


class LM(nn.Module):
    def __init__(self, c):
        super().__init__()
        n, self.loops = LAYOUT[c.variant]
        self.config = c
        self.embed = nn.Embedding(c.vocab_size, c.d_model)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.blocks = nn.ModuleList(Block(c) for _ in range(n))
        self.final = norm(c.d_model)
        self.gate = (
            nn.Parameter(torch.zeros(()))
            if self.loops and c.use_input_injection
            else None
        )
        self.depth = (
            nn.Parameter(torch.randn(self.loops, c.d_model) * 0.02)
            if self.loops and c.use_depth_emb
            else None
        )
        s = c.d_model // c.n_heads
        self.register_buffer(
            "freq", 10000 ** (-torch.arange(0, s, 2).float() / s), persistent=False
        )

    def head(self, x):
        return F.linear(self.final(x), self.embed.weight)

    def forward(self, ids, targets=None, diagnostics=None):
        angle = torch.outer(
            torch.arange(ids.size(1), device=ids.device).float(), self.freq
        )
        rope = angle.cos(), angle.sin()
        x = self.embed(ids)
        if not self.loops:
            for block in self.blocks:
                x = block(x, rope)
        else:
            x = base = self.blocks[0](x, rope)
            for i in range(self.loops):
                prev = x
                if self.gate is not None:
                    x = x + self.gate * base
                if self.depth is not None:
                    x = x + self.depth[i]
                for j in range(1, len(self.blocks) - 1):
                    x = self.blocks[j](x, rope)
                if diagnostics is not None:
                    with torch.no_grad():
                        logits = self.head(self.blocks[-1](x, rope))
                        diagnostics.update(
                            {
                                f"loop{i + 1}_l2": (x - prev)
                                .float()
                                .norm(dim=-1)
                                .mean()
                                .item(),
                                f"loop{i + 1}_cos": F.cosine_similarity(
                                    x.float(), prev.float(), dim=-1
                                )
                                .mean()
                                .item(),
                                f"loop{i + 1}_ce": F.cross_entropy(
                                    logits.flatten(0, 1), targets.flatten()
                                ).item(),
                            }
                        )
                        del logits
            x = self.blocks[-1](x, rope)
        logits = self.head(x)
        if targets is None:
            return logits
        return F.cross_entropy(logits.flatten(0, 1), targets.flatten())
