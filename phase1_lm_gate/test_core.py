import torch
from src.model import Config, LM
from phase1_finishing.branch import expand
from phase1_lm_gate.core import check, teacher, gate, quota, run, prefix, BUDGETS


def tiny():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    m = LM(
        Config(
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            d_ff=64,
            vocab_size=41,
            use_depth_emb=True,
            use_input_injection=True,
            use_qk_norm=True,
        )
    )
    expand(m)
    m.gate.data.fill_(-0.19)
    x = torch.randint(41, (3, 48))
    return m.eval().requires_grad_(False), x, torch.randint_like(x, 41)


def test_mixed():
    m, x, y = tiny()
    check(m, x, y)
    p = torch.randint(1, 5, x.shape)
    a, d = run(m, x, p)
    b, e = run(m, x, p, use_cache=True)
    assert torch.equal(d, p) and torch.equal(e, p)
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


def test_prefix():
    m, x, y = tiny()
    for g, th in [(gate(32), [0.0, 0.05, 0.1]), ("margin", [-0.1, -0.08, -0.03])]:
        prefix(m, x, g, BUDGETS["1.60"], th)


def test_teacher():
    m, x, y = tiny()
    h, p, l = teacher(m, x, y)
    assert not p.requires_grad and p.shape == (4, *x.shape)
    assert torch.equal(teacher(m, x, (y + 1) % 41)[0], h)
    g = gate(32)
    torch.nn.functional.binary_cross_entropy_with_logits(
        g(h).squeeze(-1), p[:3]
    ).backward()
    assert all(a.grad is None for a in m.parameters())
    assert all(a.grad is not None for a in g.parameters())


def test_quota():
    for q in BUDGETS.values():
        for prob in (0, 0.3, 1):
            eligible = torch.ones((7, 512), dtype=torch.bool)
            for n, total in zip(q, (512, *q)):
                raw = torch.rand(eligible.shape) < prob
                out = quota(raw, eligible, n, total)
                assert (out.sum(1) == n).all()
                assert (
                    out[:, :333] == quota(raw[:, :333], eligible[:, :333], n, total)
                ).all()
                eligible = out


def test_split():
    import numpy as np
    import pytest
    from phase1_lm_gate.experiment import split

    data = np.arange(8192, dtype="<u2")
    split(data, {"ok": data[2048:2700]}, 2, 2)
    with pytest.raises(AssertionError):
        split(data, {"duplicated": data[:513]}, 2, 2)
