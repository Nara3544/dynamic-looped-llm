import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from state_reset import (
    OP,
    QUERY,
    SET,
    SIZES,
    TABLE,
    L,
    N,
    T,
    VariableLooped,
    execute,
    splits,
)


@pytest.fixture(scope="module")
def data():
    return splits()


def test_tokenized_splits(data):
    seen = set()
    for name, (x, y, d) in data.items():
        assert x.shape == y.shape == (SIZES[name], 10)
        assert np.all((x[:, 0] >= 0) & (x[:, 0] < N))
        assert np.all((x[:, 1:-1] >= SET) & (x[:, 1:-1] < QUERY))
        assert np.all(x[:, -1] == QUERY)
        assert np.bincount(d).tolist() == [0] + [len(x) // 4] * 4
        rows = set(map(tuple, x.tolist()))
        assert len(rows) == len(x)
        assert seen.isdisjoint(rows)
        seen.update(rows)


def test_last_reset_and_labels(data):
    # Reconstruct from the suffix alone without using execute().
    for x, y, d in data.values():
        is_set = (x >= SET) & (x < OP)
        assert is_set.any(axis=1).all()
        last = T - 1 - is_set[:, ::-1].argmax(axis=1)
        np.testing.assert_array_equal(L - last, d)
        ix = np.arange(len(x))
        s = x[ix, last] - SET
        np.testing.assert_array_equal(y[ix, last], s)
        for i in range(1, 5):
            active = ix[d >= i]
            pos = last[active] + i
            s[active] = TABLE[x[active, pos] - OP, s[active]]
            np.testing.assert_array_equal(s[active], y[active, pos])
        np.testing.assert_array_equal(s, y[:, -1])


def test_prefix_irrelevant(data):
    rng = np.random.default_rng(1337)
    for x, y, d in data.values():
        changed = x.copy()
        changed[:, 0] = (x[:, 0] + rng.integers(1, N, len(x))) % N
        prefix = (np.arange(T) > 0) & (np.arange(T) < (L - d[:, None]))
        changed[prefix] = SET + (
            x[prefix] - SET + rng.integers(1, QUERY - SET, prefix.sum())
        ) % (QUERY - SET)
        assert np.all(x[prefix] != changed[prefix])
        result = execute(changed)
        for i in range(5):
            np.testing.assert_array_equal(result[d >= i, L - i], y[d >= i, L - i])
        np.testing.assert_array_equal(result[:, -1], y[:, -1])


def test_every_suffix_operation_matters(data):
    # Injective continuations preserve any difference. Distinct operations
    # must differ on every state, and no two operations commute globally.
    for i, row in enumerate(TABLE):
        assert sorted(row) == list(range(N))
        assert (row != np.arange(N)).all()
        for other in TABLE[:i]:
            assert (row != other).all()
            assert not np.array_equal(row[other], other[row])
    for x, y, d in data.values():
        changed = x.copy()
        ix = np.arange(len(x))
        changed[ix, L - d] = SET + (x[ix, L - d] - SET + 1) % N
        assert (execute(changed)[:, -1] != y[:, -1]).all()
        for i in range(4):
            changed = x[d > i].copy()
            changed[:, L - i] = OP + (changed[:, L - i] - OP + 1) % len(TABLE)
            assert (execute(changed)[:, -1] != y[d > i, -1]).all()


@pytest.mark.parametrize("dense,k", [(False, k) for k in range(1, 5)] + [(True, 1)])
@torch.no_grad()
def test_causality(data, dense, k):
    torch.manual_seed(9)
    model = VariableLooped(dense=dense).eval()
    x = torch.tensor(data["train"][0][:8])
    reference = model(x, k, aux=True)
    for boundary in range(1, T):
        alt = x.clone()
        alt[:, boundary:] = (alt[:, boundary:] + 1) % (QUERY + 1)
        for a, b in zip(reference, model(alt, k, aux=True)):
            torch.testing.assert_close(
                a[:, :boundary], b[:, :boundary], rtol=0, atol=1e-6
            )
            assert not torch.equal(a[:, boundary:], b[:, boundary:])


def test_matched_parameter_counts():
    def count(dense):
        return sum(p.numel() for p in VariableLooped(dense=dense).parameters())

    assert count(False) == count(True)


def test_gate_exact_boundaries():
    from phase23_state_reset.evaluate import gate

    counts = np.zeros((4, 4), dtype=int)
    counts[0, [0, 3]] = [900, 880]
    counts[3, [0, 3]] = [100, 250]
    assert gate(counts, 1000)["passed"]
    counts[0, 3] = 920
    assert gate(counts, 1000)["passed"]
    counts[0, 3] = 921
    assert not gate(counts, 1000)["condition1"]
    counts[0, [0, 3]] = [899, 899]
    counts[3, 3] = 249
    assert not gate(counts, 1000)["condition1"]
    assert not gate(counts, 1000)["condition2"]


def test_router_interface(data):
    torch.manual_seed(7)
    model = VariableLooped().eval()
    tokens = torch.from_numpy(data["train"][0][:12])
    with torch.inference_mode():
        h = base = model.embed(tokens)
        for k in range(1, 5):
            h = model.step(base, h, k - 1)
            torch.testing.assert_close(model.head(model.readout(h)), model(tokens, k))


def test_artifacts_if_present(data):
    """Audit saved rows, weights and all K counts against the generated data."""
    import hashlib
    import json

    from phase23_state_reset.evaluate import summary
    from state_reset import HERE, SEEDS, audit, restore

    if not (HERE / "A" / "metrics.json").exists():
        pytest.skip("Run evaluate.py first to audit saved artifacts")
    if not any((HERE / "A").glob("*.pt")):
        pytest.skip("Requires locally generated Step A checkpoints")
    for folder in (HERE / "A", HERE / "A2"):
        if not (folder / "metrics.json").exists():
            continue
        assert audit(data) == json.loads((folder / "data.json").read_text())
        results = json.loads((folder / "metrics.json").read_text())
        assert [m["seed"] for m in results["VariableLooped"]] == list(SEEDS)
        for meta in results["VariableLooped"] + [results["Dense"]]:
            path = HERE / meta["checkpoint"]
            assert (
                hashlib.sha256(path.read_bytes()).hexdigest()
                == meta["checkpoint_sha256"]
            )
            model = restore(path)
            for split in ("val", "test"):
                x, y, d = data[split]
                measured = meta[split]
                with np.load(HERE / measured["predictions"]) as rows:
                    np.testing.assert_array_equal(rows["d"], d)
                    np.testing.assert_array_equal(rows["answer"], y[:, -1])
                    correct = rows["pred"] == y[:, -1, None]
                    counts = np.stack(
                        [correct[d == depth].sum(0) for depth in range(1, 5)]
                    )
                    np.testing.assert_array_equal(counts, measured["correct"])
                    with torch.no_grad():
                        h = base = model.embed(torch.from_numpy(x[:128]))
                        for i, k in enumerate(measured["ks"]):
                            h = model.step(base, h, k - 1)
                            logits = model.head(model.readout(h))[:, -1]
                            np.testing.assert_array_equal(
                                logits.argmax(-1).numpy(), rows["pred"][:128, i]
                            )
        for split in ("val", "test"):
            expected = summary(
                [m[split]["correct"] for m in results["VariableLooped"]],
                len(data[split][0]) // 4,
            )
            assert results[split] == expected
