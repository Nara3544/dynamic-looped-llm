"""Train on MPS with a fixed horizon, no checkpoint selection."""

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from state_reset import HERE, SEEDS, N, VariableLooped, audit, splits

BATCH = 128
STEPS = 2400


def train(seed, dense, data, folder, steps=STEPS):
    t0 = time.monotonic()
    name = "Dense" if dense else "VariableLooped"
    torch.manual_seed(seed)
    config = {"dense": dense, "width": 64, "ff": 192}
    model = VariableLooped(**config).to("mps")
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, foreach=True)
    rng = np.random.default_rng(seed)
    x, y = data
    # Same examples at each update for Dense, independent of loop count.
    schedule = rng.integers(1, 5, steps)
    if dense:
        schedule.fill(1)
    rows = torch.from_numpy(rng.integers(0, len(x), (steps, BATCH))).to("mps")
    meta = {
        "name": name,
        "seed": seed,
        "config": config,
        "params": sum(p.numel() for p in model.parameters()),
        "steps": steps,
        "batch": BATCH,
        "device": "mps",
        "torch": str(torch.__version__),
        "training_k_counts": np.bincount(schedule, minlength=5)[1:].tolist(),
        "history": [],
    }
    for i, k in enumerate(schedule):
        idx = rows[i]
        a, b = x[idx], y[idx]
        if i == int(steps * 0.8):
            opt.param_groups[0]["lr"] = 0.0005
        opt.zero_grad(set_to_none=True)
        logits, trace = model(a, int(k), aux=True)
        answer_loss = F.cross_entropy(logits[:, -1], b[:, -1])
        trace_loss = F.cross_entropy(
            trace[:, 1:-1].reshape(-1, N), b[:, 1:-1].reshape(-1)
        )
        loss = answer_loss + trace_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if i == 0 or (i + 1) % 200 == 0 or i + 1 == steps:
            entry = {
                "step": i + 1,
                "k": int(k),
                "ce": answer_loss.item(),
                "aux_ce": trace_loss.item(),
                "seconds": time.monotonic() - t0,
            }
            meta["history"].append(entry)
            print(name, seed, entry, flush=True)
    path = folder / f"{name}-{seed}.pt"
    meta.update(seconds=time.monotonic() - t0, checkpoint=str(path.relative_to(HERE)))
    torch.save(
        {
            "config": config,
            "weights": {k: v.cpu() for k, v in model.state_dict().items()},
            "seed": seed,
            "steps": steps,
        },
        path,
    )
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", choices=["A", "A2"], default="A")
    parser.add_argument("--steps", type=int, default=STEPS)
    args = parser.parse_args()
    assert torch.backends.mps.is_available()
    torch.set_num_threads(2)
    folder = HERE / args.run
    folder.mkdir(exist_ok=True)
    data = splits()
    info = audit(data)
    assert not any(info["intersections"].values())
    (folder / "data.json").write_text(json.dumps(info, indent=2))
    xy = [torch.from_numpy(t).to("mps") for t in data["train"][:2]]
    for seed in SEEDS:
        train(seed, False, xy, folder, args.steps)
    train(SEEDS[0], True, xy, folder, args.steps)
