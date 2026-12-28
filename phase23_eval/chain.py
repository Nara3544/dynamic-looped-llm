"""Reuse original protocol with a one-edge warmup and length curriculum."""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2_reasoning"))
from argparse import Namespace

import torch
from tasks import ID, candidate
from train_eval import (
    LEVELS,
    LIMIT,
    LOOPS,
    VOCAB,
    Dense,
    F,
    VariableLoopedLM,
    evaluate,
    json,
    tensors,
    time,
)

a = Namespace(
    task="chain",
    device="mps",
    d=64,
    seed=42,
    steps=4000,
    batch=64,
    samples=60000,
    eval_n=1024,
    lr=0.002,
    out="phase23_eval/chain",
    curriculum=True,
)


# Sample warm-up graphs independently. They cannot overlap k>=2 graphs.
def warmup():
    rng = random.Random(42)
    rows = [candidate("chain", 1, rng) for _ in range(20000)]
    return (
        torch.tensor([[ID[t] for t in p] for p, _, _ in rows], device="mps"),
        torch.tensor([ID[y] for _, y, _ in rows], device="mps"),
    )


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
    train[1] = warmup()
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
            k = rng.choice(
                [1]
                if step < 500
                else [1, 2, 2, 2]
                if step < 1400
                else [2, 3]
                if step < 2200
                else [2, 3, 4]
            )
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
    run(a)
