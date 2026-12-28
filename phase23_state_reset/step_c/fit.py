import argparse
import json
import math
import time

import numpy as np
import torch

from local_gate import OUT, A, Gate, body, digest, objective, rollout, sr


def shorten(x, cut):
    return np.concatenate((x[:, :1], x[:, 1 + cut :]), axis=1)


def original():
    data = sr.splits()
    assert sr.audit(data) == json.loads((A / "data.json").read_text())
    return data


def training(data, mode):
    x, y, _ = data["train"]
    pools = [(x, y[:, -1].copy())]
    if mode == "variable":
        for cut in (1, 2):
            # Exact-input exclusion only. Never compute shifted validation/test scores.
            held = {
                row.tobytes()
                for key in ("val", "test")
                for row in shorten(data[key][0], cut)
            }
            xx = shorten(x, cut)
            keep = np.array([row.tobytes() not in held for row in xx])
            pools.append((xx[keep], y[keep, -1]))
    return pools


@torch.no_grad()
def validate(model, gate, val, threshold):
    x, y, d = val
    log, k = zip(*(rollout(model, b, gate, threshold) for b in x.split(512)))
    log = torch.cat(log)
    k = torch.cat(k).cpu().numpy()
    correct = log.argmax(1).cpu().numpy() == y[:, -1]
    return {
        "threshold": threshold,
        "k": float(k.mean()),
        "k4": float(k[d == 4].mean()),
        "all": 100 * float(correct.mean()),
        "hard": 100 * float(correct[d == 4].mean()),
        "ce": float(
            torch.nn.functional.cross_entropy(
                log, torch.from_numpy(y[:, -1].copy()).to(x.device)
            )
        ),
        "profile": k.mean(0).tolist(),
    }


def fit(data, mode, seed, steps, cost, batch, lr, tag):
    device = "mps"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = body(seed, device)
    config = {"width": 32}
    gate = Gate(**config).to(device)
    pools = [
        tuple(torch.from_numpy(v).to(device) for v in p) for p in training(data, mode)
    ]
    val = (torch.from_numpy(data["val"][0]).to(device), *data["val"][1:])
    opt = torch.optim.AdamW(gate.parameters(), lr=lr, foreach=True)
    rows = torch.from_numpy(rng.integers(0, 2**31, (steps, batch))).to(device)
    choices = np.resize(np.arange(len(pools)), steps)
    rng.shuffle(choices)
    start = time.monotonic()
    name = f"{tag}-{mode}-{seed}"
    history = []
    for j, pool in enumerate(choices):
        x, y = pools[pool]
        ix = rows[j] % len(x)
        t = (j + 1) / steps
        opt.param_groups[0]["lr"] = lr * (0.1 + 0.9 * (1 + math.cos(math.pi * t)) / 2)
        weight = cost * (0.2 + 0.8 * min(1.0, t / 0.35))
        temp = 1.5 - t
        logits, k = rollout(model, x[ix], gate, temperature=temp)
        loss = objective(logits, y[ix], k, weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
        opt.step()
        if (j + 1) % 150 == 0 or j + 1 == steps or j == 0:
            v = validate(model, gate, val, 0.0)
            print(
                name,
                j + 1,
                round(time.monotonic() - start, 1),
                *(round(v[f], 4) for f in ("k", "k4", "all", "hard", "ce")),
                np.round(v["profile"], 2),
                flush=True,
            )
            history.append(dict(step=j + 1, **v))
            if j + 1 >= steps // 3:
                torch.save(
                    {
                        "seed": seed,
                        "mode": mode,
                        "config": config,
                        "weights": {k: v.cpu() for k, v in gate.state_dict().items()},
                        "body_sha256": digest(A / f"VariableLooped-{seed}.pt"),
                        "threshold": 0.0,
                        "step": j + 1,
                        "recipe": {
                            "steps": steps,
                            "cost": cost,
                            "lr": lr,
                            "batch": batch,
                            "pools": [len(x) for x, y in pools],
                            "tag": tag,
                        },
                        "history": history,
                    },
                    OUT / "candidates" / f"{name}-{j + 1}.pt",
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=sr.SEEDS)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["fixed", "variable"],
        default=["fixed", "variable"],
    )
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--cost", type=float, default=0.025)
    parser.add_argument("--lr", type=float, default=0.006)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--tag", default="main")
    args = parser.parse_args()
    torch.set_num_threads(2)
    (OUT / "candidates").mkdir(exist_ok=True)
    data = original()
    for mode in args.modes:
        for seed in args.seeds:
            fit(data, mode, seed, args.steps, args.cost, args.batch, args.lr, args.tag)
