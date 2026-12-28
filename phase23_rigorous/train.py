"""Paired MPS training. Run with python -B, no evaluation or checkpoint selection."""

import hashlib
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from problems import VOCAB, split, trace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from phase3_dynamic.dynamic_model import AdaptiveConfig, DynamicLM
from src.model import LM

SEEDS = (42, 43, 44)
MODELS = ("DynamicB4", "FixedLooped", "Dense")
BATCH = 96
STEPS = 4000
COMMON = {
    "variant": "B4",
    "d_model": 64,
    "n_heads": 4,
    "n_kv_heads": 2,
    "vocab_size": len(VOCAB),
    "mode": "budget",
    "target_loops": 2,
    "budget_weight": 0.05,
}


def build(name, seed):
    torch.manual_seed(seed)
    model = DynamicLM(AdaptiveConfig(**COMMON, d_ff=128))
    if name == "DynamicB4":
        return model
    assert name in MODELS
    # Static controls reallocate 4*64 depth + 2*64 router parameters
    # into one extra SwiGLU channel in each of the two central layers.
    # Preserve every common initial weight, including the scalar base gate.
    cfg = AdaptiveConfig(**COMMON, d_ff=128, use_depth_emb=False)
    base = LM(cfg)
    base.load_state_dict(
        {k: v for k, v in model.state_dict().items() if k in base.state_dict()}
    )
    for block in base.blocks[1:-1]:
        up, down = (
            torch.nn.Linear(64, 258, bias=False),
            torch.nn.Linear(129, 64, bias=False),
        )
        with torch.no_grad():
            up.weight.view(2, 129, 64)[:, :128].copy_(block.up.weight.view(2, 128, 64))
            down.weight[:, :128].copy_(block.down.weight)
        block.up, block.down = up, down
    base.loops = 2 if name == "FixedLooped" else 1
    return base


def batches(seed):
    rng = random.Random(seed)
    for i in range(STEPS):
        k = rng.choice(
            [1]
            if i < 400
            else [1, 2, 2]
            if i < 1000
            else [2, 3]
            if i < 1800
            else [2, 3, 4, 4]
        )
        yield k, rng.choices(range(len(split(k, True))), k=BATCH)


def train(name, seed, data):
    t0 = time.monotonic()
    model = build(name, seed).to("mps").train()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, foreach=True)
    digest = hashlib.sha256()
    stats = {
        "name": name,
        "seed": seed,
        "torch": torch.__version__,
        "device": "mps",
        "params": sum(p.numel() for p in model.parameters()),
        "losses": {},
    }
    for i, (k, indices) in enumerate(batches(seed)):
        digest.update(bytes([k]) + b"".join(j.to_bytes(2, "little") for j in indices))
        x, y = data[k]
        idx = torch.tensor(indices, device="mps")
        a, b = x[idx], y[idx]
        if i == 3200:
            opt.param_groups[0]["lr"] = 0.0005
        opt.zero_grad(set_to_none=True)
        out = model(a)
        logits, cost = (
            (out["logits"], out["cost"]) if name == "DynamicB4" else (out, 0.0)
        )
        loss = (
            F.cross_entropy(logits.flatten(0, 1), b.flatten())
            + F.cross_entropy(logits[:, -1], b[:, -1])
            + cost
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if i in (0, 49) or (i + 1) % 250 == 0:
            stats["losses"][i + 1] = loss.item()
            print(
                name,
                seed,
                i + 1,
                round(loss.item(), 5),
                round(time.monotonic() - t0, 2),
                flush=True,
            )
    stats.update(seconds=time.monotonic() - t0, batch_sha256=digest.hexdigest())
    dest = HERE / f"{name}-{seed}"
    torch.save(
        {k: v.cpu() for k, v in model.state_dict().items()}, dest.with_suffix(".pt")
    )
    dest.with_suffix(".json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    assert torch.backends.mps.is_available()
    torch.set_num_threads(2)
    data = {
        k: (
            torch.tensor(split(k, True), device="mps"),
            torch.tensor([trace(x)[0] for x in split(k, True)], device="mps"),
        )
        for k in range(1, 5)
    }
    for name in MODELS:
        for seed in SEEDS:
            train(name, seed, data)
