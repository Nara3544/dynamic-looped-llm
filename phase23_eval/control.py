"""Structured positive control. One message per layer, no intermediate labels."""

import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from phase2_reasoning.tasks import ID, candidate, dataset

torch.set_num_threads(2)
device = "mps"


def transform(task, x):
    if task == "state":
        ops = {ID["+"]: 0, ID["-"]: 1, ID["if0"]: 2}
        nodes = [x[0] - 64] + [
            5 + ops[a] * 4 + b - 65 for a, b in zip(x[1:-1:2], x[2:-1:2])
        ]
        return nodes, [0] + list(range(len(nodes) - 1)), len(nodes) - 1
    edges = dict(zip(x[2:-3:3], x[:-3:3]))
    ids = {v: i for i, v in enumerate(sorted(set(edges) | set(edges.values())))}
    return (
        [int(v == x[-2]) for v in ids],
        [ids[edges.get(v, v)] for v in ids],
        ids[x[-1]],
    )


def data(task, k, n, split):
    if k == 1:
        r = random.Random(1)
        rows = [
            ([ID[t] for t in p], ID[y])
            for p, y, _ in (candidate(task, 1, r) for _ in range(n))
        ]
    else:
        rows = dataset(task, k, split, n)
    return tuple(
        torch.tensor(a, device=device)
        for a in zip(*[(*transform(task, x), y) for x, y in rows])
    )


class Local(nn.Module):
    def __init__(self, d=48):
        super().__init__()
        self.emb = nn.Embedding(17, d)
        self.layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(2 * d, 2 * d),
                    nn.GELU(),
                    nn.Linear(2 * d, d),
                    nn.LayerNorm(d),
                )
                for _ in range(2)
            ]
        )
        self.head = nn.Linear(d, 77)

    def forward(self, t, prev, q, K):
        base = x = self.emb(t)
        idx = prev.unsqueeze(-1).expand_as(x)
        for _ in range(K):
            for layer in self.layers:
                x = layer(torch.cat([base, x.gather(1, idx)], -1))
        return self.head(x[torch.arange(len(q), device=device), q])


def run(task):
    train = {
        k: data(task, k, n, "train") for k, n in enumerate([600, 550, 6000, 20000], 1)
    }
    test = {
        k: data(
            task,
            k,
            120 if task == "state" and k == 2 else 1024,
            "val" if k <= 4 else "ood",
        )
        for k in range(2, 7)
    }
    report = {}
    for name in ["Dense", "Fixed", "Variable"]:
        torch.manual_seed(42)
        r = random.Random(42)
        depth = random.Random(43)
        model = Local().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        start = time.monotonic()
        steps = 1800 if task == "state" else 400
        for i in range(steps):
            k = r.randint(1, min(4, 1 + 5 * i // steps))
            K = 1 if name == "Dense" else 2 if name == "Fixed" else depth.randint(1, 4)
            batch = train[k]
            idx = torch.tensor(r.choices(range(len(batch[0])), k=96), device=device)
            x, p, q, y = [v[idx] for v in batch]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x, p, q, K), y)
            loss.backward()
            opt.step()
            if i % 200 == 0:
                print(task, name, i, k, K, loss.item(), flush=True)
        with torch.no_grad():
            rows = {
                k: {
                    K: (model(x, p, q, K).argmax(-1) == y).float().mean().item()
                    for K in ([1] if name == "Dense" else [1, 2, 3, 4, 6, 8])
                }
                for k, (x, p, q, y) in test.items()
            }
        report[name] = {
            "rows": rows,
            "params": sum(p.numel() for p in model.parameters()),
            "seconds": time.monotonic() - start,
        }
        print(task, name, report[name], flush=True)
        (root / f"phase23_eval/control_{task}.json").write_text(
            json.dumps(report, indent=2)
        )


for task in ["chain", "state"]:
    run(task)
