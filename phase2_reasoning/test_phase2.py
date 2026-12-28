import pytest
import torch

from model import Dense, VariableLoopedLM
from tasks import LEVELS, LIMIT, VOCAB, dataset


def solve(task, x):
    seq = [VOCAB[i] for i in x]
    if task == "state":
        value = int(seq[0])
        for op, d in zip(seq[1:-1:2], seq[2:-1:2]):
            if op == "-" or op == "+" or value == 0:
                value = (value + (-1 if op == "-" else 1) * int(d)) % 5
        return tuple(seq), str(value)
    offset = 8 if task == "rules" else 0
    stop = seq.index("?")
    edges = dict(zip(seq[offset:stop:3], seq[offset + 2 : stop : 3]))
    facts = list(zip(seq[:offset:2], seq[1:offset:2]))
    key = (tuple(sorted(facts)), tuple(sorted(edges.items())))

    def end(node):
        while node in edges:
            node = edges[node]
        return node

    if task == "chain":
        return key, "yes" if end(seq[-2]) == seq[-1] else "no"
    signs = {s for s, node in facts if end(node) == seq[-1]}
    return key, "both" if len(signs) == 2 else signs.pop()


@pytest.mark.parametrize("task", LEVELS)
def test_data(task):
    seen = set()
    for k in LEVELS[task]:
        for split in ["train", "val", "ood"]:
            if (split == "ood") != (k > LIMIT[task]):
                with pytest.raises(ValueError):
                    dataset(task, k, split, 1)
                continue
            small = task == "state" and k == 2
            n = (
                (550 if small else 4096)
                if split == "train"
                else (120 if small else 256)
            )
            data = dataset(task, k, split, n)
            assert data[:100] == dataset(task, k, split, 100)
            for x, y in data:
                key, answer = solve(task, x)
                assert key not in seen
                seen.add(key)
                assert VOCAB[y] == answer


@pytest.mark.parametrize("loops", [None, 1, 2, 3, 4, 6, 8])
def test_causal_and_grad(loops):
    torch.manual_seed(1)
    model = (VariableLoopedLM if loops else Dense)(len(VOCAB), 32)
    args = [loops] if loops else []
    x = torch.randint(len(VOCAB), (3, 13))
    out = model(x, *args)
    assert out.shape == (3, 13, len(VOCAB))
    out[:, -1].square().mean().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
        for p in model.parameters()
    )
    changed = x.clone()
    changed[:, 7:] = (changed[:, 7:] + 1) % len(VOCAB)
    torch.testing.assert_close(out[:, :7], model(changed, *args)[:, :7])


def test_sampling():
    model = VariableLoopedLM(len(VOCAB), 32)
    assert sum(p.numel() for p in model.parameters()) == sum(
        p.numel() for p in Dense(len(VOCAB), 32).parameters()
    )
    counts = []
    model.blocks.register_forward_hook(lambda *args: counts.append(1))
    depths = set()
    for _ in range(32):
        counts.clear()
        model(torch.ones(1, 5, dtype=torch.long))
        depths.add(len(counts))
    assert depths == {1, 2, 3, 4}
