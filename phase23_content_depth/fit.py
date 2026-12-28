"""Train on train, choose the checkpoint and threshold strictly on val."""

import json
import math

import numpy as np
import torch

from phase23_content_depth.model import load, prior, save
from phase23_content_depth.tasks import HERE, SEEDS, splits
from phase23_content_depth.train import forced

RECIPES = [(0.006, 0.03), (0.0035, 0.12), (0.0035, 0.35)]
STEPS = 900
THRESHOLDS = [-2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0]


@torch.inference_mode()
def validate(model, gate, val, tau):
    x, y, d = val
    scores, ks = zip(*(prior.rollout(model, b, gate, tau) for b in x.split(1024)))
    ok = torch.cat(scores).argmax(-1).cpu().numpy() == y[:, -1]
    k = torch.cat(ks).cpu().numpy()
    return {
        "tau": tau,
        "acc": float(100 * ok.mean()),
        "hard": float(100 * ok[d == 4].mean()),
        "k": float(k.mean()),
        "by_depth": [float(k[d == j].mean()) for j in range(1, 5)],
    }


def rank(row, fixed):
    # Prefer cheaper runs among high-accuracy candidates. No control/test scores used.
    short = max(0.0, np.mean(fixed) - row["acc"] - 0.35) + max(
        0.0, fixed[3] - row["hard"] - 0.5
    )
    return (row["k"] > 2.18, short, row["k"], -row["hard"], -row["acc"])


def fit(seed, train, val):
    path = HERE / f"body-{seed}.pt"
    model = load(path)
    a = forced(model, val)
    assert a[1][0] >= 95 and a[4][-1] - a[1][-1] >= 20
    x, y = [torch.from_numpy(z).to("mps") for z in (train[0], train[1][:, -1].copy())]
    valid = (torch.from_numpy(val[0]).to("mps"), *val[1:])
    history = []
    best = None
    for lr, cost in RECIPES:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        gate = prior.Gate().to("mps")
        opt = torch.optim.AdamW(gate.parameters(), lr=lr, foreach=True)
        rows = torch.from_numpy(rng.integers(0, len(x), (STEPS, 128))).to("mps")
        for step in range(1, STEPS + 1):
            t = step / STEPS
            opt.param_groups[0]["lr"] = lr * (0.1 + 0.45 * (1 + math.cos(math.pi * t)))
            ix = rows[step - 1]
            logits, k = prior.rollout(model, x[ix], gate, temperature=1.5 - t)
            loss = prior.objective(
                logits, y[ix], k, cost * (0.2 + 0.8 * min(1.0, t / 0.35))
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
            opt.step()
            if step >= 300 and step % 150 == 0:
                for tau in THRESHOLDS:
                    row = dict(
                        lr=lr, cost=cost, step=step, **validate(model, gate, valid, tau)
                    )
                    history.append(row)
                    if best is None or rank(row, a[4]) < rank(best, a[4]):
                        best = row
                        save(gate, HERE / f"gate-{seed}.pt")
                print(seed, lr, cost, step, "best", best, flush=True)
    return {
        "seed": seed,
        "body_sha256": prior.digest(path),
        "gate_sha256": prior.digest(HERE / f"gate-{seed}.pt"),
        "forced_val": a,
        "best": best,
        "history": history,
    }


if __name__ == "__main__":
    torch.set_num_threads(2)
    data = splits()
    records = []
    for seed in SEEDS:
        result = fit(seed, data["train"], data["val"])
        (HERE / f"val-{seed}.json").write_text(json.dumps(result, indent=2))
        records.append({k: v for k, v in result.items() if k != "history"})
    (HERE / "locked.json").write_text(json.dumps(records, indent=2))
