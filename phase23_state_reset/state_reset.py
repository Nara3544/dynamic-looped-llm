"""Fixed-length reset programs and the recurrent model used in Step A."""

import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
L = 8
T = L + 2
N = 8
SET = N  # tokens 8..15 each encode one SET(value)
OP = SET + N
TABLE = np.array(
    [
        [7, 3, 6, 5, 0, 2, 4, 1],
        [5, 0, 4, 7, 6, 1, 2, 3],
        [1, 5, 7, 6, 3, 4, 0, 2],
        [4, 7, 0, 2, 1, 6, 3, 5],
        [3, 4, 1, 0, 2, 7, 5, 6],
        [2, 6, 3, 1, 5, 0, 7, 4],
    ],
    dtype=np.int64,
)
QUERY = OP + len(TABLE)
VOCAB = (
    [f"INIT_{i}" for i in range(N)]
    + [f"SET_{i}" for i in range(N)]
    + list("ABCDEF")
    + ["?"]
)
SIZES = {"train": 65536, "val": 8192, "test": 8192}
DATA_SEED = 20261228
SEEDS = (42, 43, 44)


def execute(x):
    """Return post-operation states (including initial state), plus the answer at ?."""
    y = np.empty_like(x)
    y[:, 0] = x[:, 0]
    for t in range(1, L + 1):
        token = x[:, t]
        reset = token < OP
        y[:, t] = np.where(
            reset, token - SET, TABLE[np.maximum(0, token - OP), y[:, t - 1]]
        )
    y[:, -1] = y[:, -2]
    return y


def splits():
    rng = np.random.default_rng(DATA_SEED)
    seen = set()
    out = {}
    for name, count in SIZES.items():
        xs = []
        for d in range(1, 5):
            remaining = count // 4
            while remaining:
                x = rng.integers(OP, QUERY, (remaining, T))
                x[:, 0] = rng.integers(0, N, remaining)
                x[:, -1] = QUERY
                last = L - d
                prefix = x[:, 1:last]
                prefix[:] = np.where(
                    rng.random(prefix.shape) < 0.25,
                    rng.integers(SET, OP, prefix.shape),
                    prefix,
                )
                x[:, last] = rng.integers(SET, OP, remaining)
                for row in x:
                    key = row.tobytes()
                    if key not in seen:
                        seen.add(key)
                        xs.append(row)
                        remaining -= 1
        x = np.stack(xs)
        d = np.repeat(np.arange(1, 5), count // 4)
        order = rng.permutation(count)
        x = x[order]
        out[name] = x, execute(x), d[order]
    return out


def audit(data):
    keys = {s: set(map(tuple, x.tolist())) for s, (x, y, d) in data.items()}
    return {
        "length": T,
        "L": L,
        "data_seed": DATA_SEED,
        "vocab": VOCAB,
        "table": TABLE.tolist(),
        "splits": {
            s: {
                "n": len(x),
                "unique": len(keys[s]),
                "by_depth": np.bincount(d)[1:].tolist(),
                "sha256": hashlib.sha256(x.tobytes()).hexdigest(),
            }
            for s, (x, y, d) in data.items()
        },
        "intersections": {
            f"{a}/{b}": len(keys[a] & keys[b])
            for a, b in [("train", "val"), ("train", "test"), ("val", "test")]
        },
    }


class Block(nn.Module):
    def __init__(self, width, ff):
        super().__init__()
        self.pre = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, ff, bias=False),
            nn.GELU(),
            nn.Linear(ff, width, bias=False),
        )
        h = width // 4
        angle = torch.outer(
            torch.arange(T), 10000 ** (-torch.arange(0, h, 2).float() / h)
        )
        self.register_buffer("cos", angle.cos(), persistent=False)
        self.register_buffer("sin", angle.sin(), persistent=False)

    def rotate(self, z):
        a, b = z.chunk(2, -1)
        c, s = self.cos[: z.size(2)], self.sin[: z.size(2)]
        return torch.cat((a * c - b * s, b * c + a * s), -1)

    def forward(self, x):
        b, t, w = x.shape
        q, k, v = (
            self.qkv(self.pre(x))
            .view(b, t, 3, 4, w // 4)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        a = F.scaled_dot_product_attention(
            self.rotate(q), self.rotate(k), v, is_causal=True
        )
        x = x + self.out(a.transpose(1, 2).reshape(b, t, w))
        return x + self.ff(x)


class VariableLooped(nn.Module):
    """The recurrent state after step() is accessible to frozen Step B routers."""

    def __init__(self, dense=False, width=64, ff=192):
        super().__init__()
        self.dense = dense
        self.embed = nn.Embedding(len(VOCAB), width)
        nn.init.normal_(self.embed.weight, std=0.35)
        self.core = Block(width, ff + 2 if dense else ff)
        self.readout = Block(width, ff)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, N))
        self.depth = None if dense else nn.Parameter(torch.randn(4, width) * 0.02)

    def step(self, base, h, i):
        if self.dense:
            if i != 0:
                raise ValueError("Dense has only one pass")
            return self.core(base)
        return self.core(0.5 * h + 0.5 * base + self.depth[i])

    def forward(self, tokens, loops, aux=False):
        if loops not in (1, 2, 3, 4):
            raise ValueError(loops)
        h = base = self.embed(tokens)
        for i in range(loops):
            h = self.step(base, h, i)
        logits = self.head(self.readout(h))
        if aux:
            return logits, self.head(h)
        return logits


def restore(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = VariableLooped(**checkpoint["config"])
    model.load_state_dict(checkpoint["weights"])
    return model.to(device).eval()
