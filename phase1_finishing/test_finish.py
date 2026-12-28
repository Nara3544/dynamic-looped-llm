from pathlib import Path
import numpy as np
import pytest
import torch
from src.model import Config, LM
from phase1_finishing.branch import draw, build, verify_budget, STEPS
from phase1_finishing.prepare import OLD, NEW, VAL, keys, SIZE


def test_budget():
    verify_budget()
    steps = range(1, STEPS + 1)
    assert set(draw("A", s) for s in steps) == {2}
    assert set(draw("B", s) for s in steps) == {1, 2, 3, 4}


def test_extend_and_prefix():
    torch.manual_seed(42)
    cfg = Config(
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=96,
        vocab_size=128,
        use_depth_emb=True,
        use_input_injection=True,
    )
    x = torch.randint(128, (2, 16))
    old = LM(cfg)
    opt = torch.optim.AdamW(old.parameters())
    old(x, x).backward()
    opt.step()
    state = dict(
        signature=dict(config=vars(cfg)),
        model=old.state_dict(),
        optimizer=opt.state_dict(),
    )
    for branch in ("A", "B"):
        m, o = build(state, branch, "cpu")
        assert torch.equal(old(x), m(x))
        if branch == "B":
            assert not m.depth[2:].any()
            for key in ["exp_avg", "exp_avg_sq"]:
                assert torch.equal(o.state[m.depth][key][:2], opt.state[old.depth][key])
                assert not o.state[m.depth][key][2:].any()
            y = x.clone()
            y[:, 8:] = (x[:, 8:] + 1) % 128
            for k in (1, 2, 3, 4):
                m.loops = k
                assert torch.equal(m(x)[:, :8], m(y)[:, :8])
                o.zero_grad()
                m(x, x).backward()
                o.step()
            assert m.depth[2:].abs().sum() > 0


@pytest.mark.skipif(not OLD.exists(), reason="requires persisted V5 corpus")
def test_real_data():
    def read(path):
        return np.memmap(path, mode="r", dtype="<u2")

    train = read(NEW / "train.bin")
    assert len(train) == SIZE + 1
    stream = set(keys(train))
    assert len(stream) == SIZE // 512
    # Last 256 targets are split into 128 per rank.
    tails = [
        train[SIZE - 256 : SIZE - 128].tobytes(),
        train[SIZE - 128 : SIZE].tobytes(),
    ]
    assert len(set(tails)) == 2
    assert all(t not in train[: SIZE - 256].tobytes() for t in tails)
    for f in [*VAL, "train.bin"]:
        old = read(OLD / f)
        assert stream.isdisjoint(keys(old))
        contents = old.tobytes()
        assert all(t not in contents for t in tails)
        if f in VAL:
            assert contents == (NEW / f).read_bytes()
            tail = (len(old) - 1) % 512
            if tail:
                assert old[-tail - 1 : -1].tobytes() not in train.tobytes()


def test_batches(monkeypatch):
    from phase1_finishing import train

    # Trace all positions, without allocating a 100M token tensor.
    monkeypatch.setattr(
        train, "sequences", lambda _, starts, width=512: (list(starts), width)
    )
    order = np.random.default_rng(42).permutation(SIZE // 512)
    offsets = []
    for i in range(1, STEPS + 1):
        for rank in [0, 1]:
            local = 0
            for (indices, width), nt in train.batches(None, order, i, rank):
                offsets.extend((start, width) for start in indices)
                local += nt
            assert 2 * local == min(train.G, SIZE - train.G * (i - 1))
    pos = 0
    for start, width in sorted(offsets):
        assert start == pos
        pos += width
    assert pos == SIZE
