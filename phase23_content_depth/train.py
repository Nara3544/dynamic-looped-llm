import json
import time

import numpy as np
import torch
from torch.nn import functional as F

from phase23_content_depth.model import VariableLooped, save
from phase23_content_depth.tasks import HERE, SEEDS, N, audit, splits

STEPS = 2400
BATCH = 128


@torch.inference_mode()
def forced(model, data):
    x, y, d = data
    inputs = torch.from_numpy(x).to("mps")
    results = {}
    for k in range(1, 5):
        pred = (
            torch.cat([model(b, k)[:, -1].argmax(-1) for b in inputs.split(512)])
            .cpu()
            .numpy()
        )
        results[k] = [
            float(100 * (pred[d == j] == y[d == j, -1]).mean()) for j in range(1, 5)
        ]
    return results


def train(seed, data):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = VariableLooped().to("mps")
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, foreach=True)
    x, y = [torch.from_numpy(z).to("mps") for z in data["train"][:2]]
    schedule = rng.integers(1, 5, STEPS)
    rows = torch.from_numpy(rng.integers(0, len(x), (STEPS, BATCH))).to("mps")
    start = time.monotonic()
    for i, k in enumerate(schedule):
        if i == int(0.8 * STEPS):
            opt.param_groups[0]["lr"] = 0.0005
        ix = rows[i]
        a, b = x[ix], y[ix]
        opt.zero_grad(set_to_none=True)
        logits, trace = model(a, int(k), aux=True)
        loss = F.cross_entropy(logits[:, -1], b[:, -1]) + F.cross_entropy(
            trace[:, 1:-1].reshape(-1, N), b[:, 1:-1].reshape(-1)
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (i + 1) % 200 == 0 or i == 0:
            print(
                seed,
                i + 1,
                k,
                round(loss.item(), 4),
                round(time.monotonic() - start, 2),
                flush=True,
            )
        if (i + 1) % 800 == 0:
            print("val", seed, i + 1, forced(model, data["val"]), flush=True)
    save(model, HERE / f"body-{seed}.pt")


if __name__ == "__main__":
    torch.set_num_threads(2)
    print(
        "torch", torch.__version__, "mps", torch.backends.mps.is_available(), flush=True
    )
    data = splits()
    info = audit(data)
    assert not any(info["intersections"].values())
    (HERE / "data.json").write_text(json.dumps(info, indent=2))
    for seed in SEEDS:
        train(seed, data)
