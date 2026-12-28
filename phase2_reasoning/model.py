import math

import torch
import torch.nn.functional as F
from torch import nn


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)
        )

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = (
            self.qkv(self.norm(x))
            .view(b, t, 3, 4, d // 4)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(x)


class Dense(nn.Module):
    def __init__(self, vocab, d=208):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.randn(64, d) * 0.5)
        self.blocks = nn.Sequential(Block(d), Block(d))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, vocab))

    def encode(self, tokens):
        return self.emb(tokens) + self.pos[: tokens.shape[1]]

    def forward(self, tokens):
        return self.head(self.blocks(self.encode(tokens)))


class VariableLoopedLM(Dense):
    def __init__(self, vocab, d=208, k_train=4, seed=42):
        super().__init__(vocab, d)
        import random

        self.rng = random.Random(seed)
        self.k_train = k_train
        freq = torch.exp(-math.log(10000) * torch.arange(0, d, 2) / d)
        self.register_buffer("freq", freq)

    def forward(self, tokens, loops=None):
        if loops is None:
            loops = self.rng.randint(1, self.k_train) if self.training else self.k_train
        if loops < 1:
            raise ValueError("loops must be positive")
        base = x = self.encode(tokens)
        for i in range(loops):
            phase = self.freq * i
            depth = torch.cat([phase.sin(), phase.cos() - 1])
            x = self.blocks(0.8 * x + 0.2 * base + 0.1 * depth)
        return self.head(x)
