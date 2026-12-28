"""Predict a copy or XOR from four bits and a postfix operation."""

import argparse
import time

import torch

from dynamic_model import AdaptiveConfig, DynamicLM


def batch(n):
    a, b, c, d, op = torch.randint(2, (5, n))
    ids = torch.stack([a, b, c, d, op + 2], 1)
    targets = torch.full_like(ids, -100)
    targets[:, -1] = torch.where(op.bool(), a ^ b ^ c ^ d, a)
    return ids, targets, op


def main(steps):
    torch.manual_seed(17)
    torch.set_num_threads(1)
    model = DynamicLM(
        AdaptiveConfig(
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            d_ff=64,
            vocab_size=4,
            mode="budget",
            target_loops=1.5,
            budget_weight=0.3,
        )
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    start = time.monotonic()
    for i in range(steps):
        ids, y, _ = batch(64)
        out = model(ids, y)
        opt.zero_grad()
        out["loss"].backward()
        opt.step()
        if i in (99, 499, 999, steps - 1):
            print(
                i + 1, round(time.monotonic() - start, 2), out["ce"].item(), flush=True
            )
            evaluate(model)


@torch.no_grad()
def evaluate(model):
    model.eval()
    ids, y, op = batch(512)
    hard = model(ids, sparse=False)
    soft = model(ids, hard=False)
    print("all hard", hard["mean_loops"].item())
    for j, name in enumerate(["copy", "xor"]):
        m = op == j
        n = hard["loops"][m, -1].float().mean().item()
        print(name, "second pass", "█" * round(40 * (n - 1)), f"{n - 1:.1%}")
        expected = soft["loops"][m, -1].mean().item()
        acc = (hard["logits"][m, -1].argmax(-1) == y[m, -1]).float().mean().item()
        print(
            f"{name}: n={int(m.sum())} loops={n:.3f} expected={expected:.3f} accuracy={acc:.2%}",
            flush=True,
        )
    model.train()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=4000)
    main(parser.parse_args().steps)
