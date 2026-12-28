import dataclasses
import json
import random
import sys
import time
from pathlib import Path

import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from phase2_reasoning.tasks import ID, VOCAB, candidate, dataset
from phase3_dynamic.dynamic_model import AdaptiveConfig, DynamicLM

torch.manual_seed(42)
torch.set_num_threads(2)
rng = random.Random(42)
device = "mps"


task = "chain" if "--chain" in sys.argv else "state"
atomic = "--atomic" in sys.argv
if atomic:
    from atomic import pack, targets


def tensors(rows, train=True):
    if atomic:
        rows = [(pack(x), targets(x, y) if train else y) for x, y in rows]
    x, y = zip(*rows)
    return torch.tensor(x, device=device), torch.tensor(y, device=device)


train = {
    k: tensors(dataset(task, k, "train", n))
    for k, n in enumerate([550, 6500, 50000] if task == "state" else [60000] * 3, 2)
}
warm = random.Random(1)
train[1] = tensors(
    [
        ([ID[t] for t in p], ID[y])
        for p, y, _ in (
            candidate(task, 1, warm) for _ in range(600 if task == "state" else 20000)
        )
    ]
)
test = {
    k: tensors(
        dataset(
            task,
            k,
            "val" if k <= 4 else "ood",
            120 if task == "state" and k == 2 else 1024,
        ),
        False,
    )
    for k in range(2, 7)
}
cfg = AdaptiveConfig(
    variant="B4",
    d_model=64,
    n_heads=4,
    n_kv_heads=2,
    d_ff=128,
    vocab_size=len(VOCAB),
    mode="budget",
    target_loops=2,
    budget_weight=0.05,
)
model = DynamicLM(cfg).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=0.002)
start = time.monotonic()
report = {
    "config": dataclasses.asdict(cfg),
    "torch": torch.__version__,
    "params": sum(p.numel() for p in model.parameters()),
    "history": {},
}


@torch.no_grad()
def evaluate(step):
    model.eval()
    rows = {}
    for k, (x, y) in test.items():
        if step < 4000 and k > 4:
            continue
        counts = []
        hits = []
        for a, b in zip(x.split(128), y.split(128)):
            out = model(a, hard=True, sparse=False)
            counts.extend(out["loops"][:, -1].tolist())
            hits.extend((out["logits"][:, -1].argmax(-1) == b).tolist())
        rows[k] = {
            "n": len(y),
            "accuracy": sum(hits) / len(y),
            "loops": sum(counts) / len(y),
            "histogram": [counts.count(i) for i in range(1, 5)],
        }
    report["history"][step] = rows
    report["seconds"] = time.monotonic() - start
    (
        root
        / (
            "phase23_eval/atomic.json"
            if atomic
            else "phase23_eval/router_chain.json"
            if task == "chain"
            else "phase23_eval/router.json"
        )
    ).write_text(json.dumps(report, indent=2))
    print(step, report["seconds"], rows, flush=True)
    model.train()


for step in range(4000):
    k = rng.choice(
        [1]
        if step < 400
        else [1, 2, 2]
        if step < 1000
        else [2, 3]
        if step < 1800
        else [2, 3, 4, 4]
    )
    x, y = train[k]
    idx = torch.tensor(rng.choices(range(len(y)), k=96), device=device)
    if step == 3200:
        opt.param_groups[0]["lr"] = 0.0005
    opt.zero_grad(set_to_none=True)
    out = model(x[idx])
    ce = torch.nn.functional.cross_entropy
    if atomic:
        loss = (
            ce(out["logits"].flatten(0, 1), y[idx].flatten())
            + ce(out["logits"][:, -1], y[idx, -1])
            + out["cost"]
        )
    else:
        loss = ce(out["logits"][:, -1], y[idx]) + out["cost"]
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if step % 100 == 0:
        print(step, k, loss.item(), time.monotonic() - start, flush=True)
    if (step + 1) % 500 == 0:
        evaluate(step + 1)
