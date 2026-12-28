"""Original state prompts. Auxiliary loss on intermediate operand positions."""

import hashlib

from chain import (
    ID,
    LEVELS,
    LIMIT,
    LOOPS,
    VOCAB,
    Dense,
    F,
    Path,
    VariableLoopedLM,
    a,
    candidate,
    evaluate,
    json,
    random,
    tensors,
    time,
    torch,
)
from tasks import dataset

a.task = "state"
a.out = "phase23_eval/prefix"
a.steps = 6000
a.d = 96
a.batch = 96
a.samples = 50000
a.lr = 0.0015


def labels(x, y):
    prompt = [VOCAB[i] for i in x]
    out = [-100] * len(x)
    s = int(prompt[0])
    for j in range(2, len(x) - 1, 2):
        d = int(prompt[j])
        s = (s + {"+": d, "-": -d, "if0": d if s == 0 else 0}[prompt[j - 1]]) % 5
        if (
            j == 2
            or hashlib.sha256(repr(tuple(prompt[: j + 1])).encode()).digest()[0] >= 51
        ):
            out[j] = 64 + s
    assert s + 64 == y
    out[-1] = y
    return out


def train_data(k, n):
    if k == 1:
        rng = random.Random(42)
        rows = [
            ([ID[t] for t in p], ID[y])
            for p, y, _ in (candidate("state", 1, rng) for _ in range(n))
        ]
    else:
        rows = dataset("state", k, "train", n)
    return torch.tensor([x for x, y in rows], device="mps"), torch.tensor(
        [labels(x, y) for x, y in rows], device="mps"
    )


def run(a):
    torch.set_num_threads(2)
    train = {k: train_data(k, n) for k, n in enumerate([600, 550, 6500, 50000], 1)}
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
            k = rng.choice(
                [1]
                if step < 400
                else [1, 2, 2, 2]
                if step < 1300
                else [2, 3]
                if step < 2800
                else [2, 3, 4, 4, 4]
            )
            x, y = train[k]
            idx = torch.tensor(rng.choices(range(len(x)), k=a.batch), device=a.device)
            if step == 4800:
                opt.param_groups[0]["lr"] = 0.0004
            opt.zero_grad(set_to_none=True)
            if a.curriculum and name == "VariableLooped":
                model.k_train = min(4, 1 + step * 6 // a.steps)
            logits = model(x[idx], 2) if name == "FixedLooped" else model(x[idx])
            loss = F.cross_entropy(
                logits.flatten(0, 1), y[idx].flatten()
            ) + F.cross_entropy(logits[:, -1], y[idx, -1])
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
