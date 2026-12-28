"""MPS evaluation. Save full predictions so statistical analysis needs no refits."""

import argparse
import itertools
import time

import numpy as np
import torch

from problems import matched, split, trace
from train import HERE, MODELS, SEEDS, build


def replay(model, ids, counts):
    """Force a precomputed depth per token, preserving halted states as prefix KV.

    This is the dense hard reference path. Run the router at every non-final
    step even for a forced assignment, but do not use its output for stopping.
    """
    angle = torch.outer(
        torch.arange(ids.size(1), device=ids.device).float(), model.freq
    )
    rope = angle.cos(), angle.sin()
    x = base = model.blocks[0](model.embed(ids), rope)
    for i in range(model.loops):
        prev = x
        live = (counts > i).unsqueeze(-1)
        x = torch.where(live, x + model.gate * base + model.depth[i], prev)
        for block in model.blocks[1:-1]:
            x = torch.where(live, block(x, rope), prev)
        if i + 1 < model.loops:
            model.router(x).sigmoid()
    return model.head(model.blocks[-1](x, rope))


def labels(rows):
    y, simple, fires = zip(*((a[-1], b, c) for a, b, c in map(trace, rows)))
    return tuple(np.asarray(arr, dtype=np.int8) for arr in (y, simple, fires))


def load(name, seed, device):
    model = build(name, seed)
    state = torch.load(
        HERE / f"{name}-{seed}.pt", map_location="cpu", weights_only=True
    )
    model.load_state_dict(state)
    return model.eval().to(device)


@torch.inference_mode()
def predict(model, rows, dynamic, device="mps", batch=512):
    outputs = []
    for ids in torch.tensor(rows, device=device).split(batch):
        if dynamic:
            result = model(ids, hard=True, sparse=False)
            counts = result["loops"]
            pred = [result["logits"][:, -1].argmax(-1)]
            for k in range(1, 5):
                logits = replay(model, ids, torch.full_like(ids, k))
                pred.append(logits[:, -1].argmax(-1))
            outputs.append(torch.cat([torch.stack(pred, 1), counts], 1))
        else:
            outputs.append(model(ids)[:, -1].argmax(-1)[:, None])
    return torch.cat(outputs).cpu().numpy().astype(np.int8)


@torch.inference_mode()
def crossed(model, groups, device="mps", chunk=50):
    """All receiver by donor potential outcomes. Diagonal must match hard eval."""
    schedules, predictions = [], []
    ids = torch.tensor(groups, device=device)
    _g, n, length = ids.shape
    for sub in ids.split(chunk):
        x = sub.flatten(0, 1)
        own = model(x, hard=True, sparse=False)
        counts = own["loops"].view(-1, n, length)
        schedules.append(counts)
        cols = []
        for offset in range(n):
            forced = counts.roll(-offset, 1).flatten(0, 1)
            logits = replay(model, x, forced)
            if offset == 0:
                torch.testing.assert_close(logits, own["logits"], atol=1e-6, rtol=0)
            cols.append(logits[:, -1].argmax(-1))
        predictions.append(torch.stack(cols, 1).view(-1, n, n))
    # Column j is the absolute donor index within the same matched bag.
    offsets = torch.cat(predictions).cpu().numpy()
    idx = np.arange(n)
    grid = np.take_along_axis(
        offsets, ((idx[None, :] - idx[:, None]) % n)[None], axis=2
    )
    return (torch.cat(schedules).cpu().numpy().astype(np.int8), grid.astype(np.int8))


def evaluate(name, seed):
    t0 = time.monotonic()
    model = load(name, seed, "mps")
    results = {}
    for k in range(2, 7):
        rows = split(k)
        results[f"k{k}"] = predict(model, rows, name == "DynamicB4")
        print(name, seed, k, len(rows), round(time.monotonic() - t0, 2), flush=True)
    if name == "DynamicB4":
        results["schedules"], results["grid"] = crossed(model, matched())
    np.savez_compressed(HERE / f"{name}-{seed}.npz", **results)
    print("saved", name, seed, round(time.monotonic() - t0, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    for name, seed in itertools.product(MODELS, SEEDS):
        if (not args.model or args.model == name) and (
            not args.seed or args.seed == seed
        ):
            evaluate(name, seed)
