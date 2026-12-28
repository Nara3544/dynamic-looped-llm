import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from model import Dense, VariableLoopedLM
from tasks import LEVELS, LIMIT, VOCAB, dataset

LOOPS = [1, 2, 3, 4, 6, 8]


def tensors(a, k, split, n):
    x, y = zip(*dataset(a.task, k, split, n, a.seed))
    return torch.tensor(x, device=a.device), torch.tensor(y, device=a.device)


@torch.no_grad()
def evaluate(model, data, loops, batch):
    model.eval()
    hits = []
    for x, y in zip(*(t.split(batch) for t in data)):
        logits = model(x, loops) if loops else model(x)
        hits.append(logits[:, -1].argmax(-1) == y)
    return torch.cat(hits).sum().item() / len(data[0])


def run(a):
    torch.set_num_threads(4)
    train = {
        k: tensors(
            a,
            k,
            "train",
            min(a.samples, {2: 550, 3: 6500, 4: 80000}.get(k, a.samples))
            if a.task == "state"
            else a.samples,
        )
        for k in LEVELS[a.task]
        if k <= LIMIT[a.task]
    }
    test = {
        k: tensors(
            a,
            k,
            "ood" if k > LIMIT[a.task] else "val",
            min(a.eval_n, {2: 120, 3: 1500, 4: 19000}.get(k, a.eval_n))
            if a.task == "state"
            else a.eval_n,
        )
        for k in LEVELS[a.task]
    }
    report = {"config": vars(a), "torch": torch.__version__, "models": {}}
    md = [
        f"# {a.task} · Exact match (%)",
        "",
        "|Model|k|Split|n|Dense|1|2|3|4|6|8|",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    path = Path(a.out or a.task)
    for name in ["Dense", "FixedLooped", "VariableLooped"]:
        start = time.monotonic()
        torch.manual_seed(a.seed)
        rng = random.Random(a.seed)
        model = (
            Dense(len(VOCAB), a.d)
            if name == "Dense"
            else VariableLoopedLM(len(VOCAB), a.d, seed=a.seed)
        ).to(a.device)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
        for step in range(a.steps):
            k = rng.choice(list(train))
            x, y = train[k]
            idx = torch.tensor(rng.choices(range(len(x)), k=a.batch), device=a.device)
            opt.zero_grad(set_to_none=True)
            if a.curriculum and name == "VariableLooped":
                model.k_train = min(4, 1 + step * 6 // a.steps)
            logits = model(x[idx], 2) if name == "FixedLooped" else model(x[idx])
            loss = F.cross_entropy(logits[:, -1], y[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % 100 == 0:
                print(name, step, round(loss.item(), 3), flush=True)
        rows = {}
        for k, data in test.items():
            split = "ood" if k > LIMIT[a.task] else "val"
            scores = {
                str(l or "Dense"): evaluate(model, data, l, a.batch)
                for l in ([None] if name == "Dense" else LOOPS)
            }
            rows[k] = {"split": split, "n": len(data[0]), "accuracy": scores}
            cells = [
                f"{100 * scores[str(l)]:.2f}" if str(l) in scores else "—"
                for l in ["Dense"] + LOOPS
            ]
            md.append(f"|{name}|{k}|{split}|{len(data[0])}|" + "|".join(cells) + "|")
        report["models"][name] = {
            "params": sum(p.numel() for p in model.parameters()),
            "seconds": time.monotonic() - start,
            "rows": rows,
        }
        path.with_suffix(".json").write_text(json.dumps(report, indent=2))
        path.with_suffix(".md").write_text("\n".join(md) + "\n")
        print(name, report["models"][name]["seconds"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=LEVELS, default="chain")
    p.add_argument(
        "--device",
        default="cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu",
    )
    for arg, default in {
        "seed": 42,
        "d": 208,
        "steps": 600,
        "batch": 64,
        "samples": 4096,
        "eval_n": 256,
    }.items():
        p.add_argument("--" + arg, type=int, default=default)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--out")
    p.add_argument("--curriculum", action="store_true")
    run(p.parse_args())
