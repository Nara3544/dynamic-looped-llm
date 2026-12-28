from unittest.mock import patch
import torch
import numpy as np
import pytest
from phase1_rezero.test_model import make
from phase1_distill_gate import experiment as e


def test_targets():
    x = torch.tensor([[[1.0, 5.0, 3.0]]], requires_grad=True)
    t = e.targets(x)
    assert t["margin"].item() == -2
    torch.testing.assert_close(
        t["entropy"], torch.distributions.Categorical(logits=x).entropy()
    )
    assert not any(v.requires_grad for v in t.values())


@pytest.mark.parametrize("name", [*e.STUDENTS, *e.TEACHERS])
def test_prefix_and_head_calls(name):
    _, _, m, *_ = make()
    m.eval().requires_grad_(False)
    m.alpha.copy_(torch.tensor([-0.071, -0.032]))
    x = torch.randint(128, (2, 512))
    p = e.gate(name, 32).eval() if name in e.STUDENTS else name
    _, r, h = e.first(m, x)
    s = e.score(m, h, r, p)
    for q in e.BUDGETS.values():
        th = e.calibrate(s, q)
        e.prefix(m, x, p, q, th)
        with patch.object(m, "head", wraps=m.head) as head:
            logits, d, _ = e.forward(m, x, p, q, th)
            assert head.call_count == (1 if name in e.STUDENTS else 2)
        with patch.object(e.core, "step", e.step):
            ref, rd = e.core.run(m, x, "margin" if name == "margin" else d, q, th)
            assert torch.equal(rd, d) and torch.equal(logits, ref)


def test_quota():
    for q in e.BUDGETS.values():
        for width in (1, 76, 257, 511, 512):
            s = torch.stack([torch.ones(width), torch.zeros(width), torch.rand(width)])
            d = e.route(s, q, [0.5, 0.7, 0.9])
            for i, n in enumerate(e.ev.tail_limits(q, width), 1):
                assert ((d > i).sum(1) == n).all()


def test_splits():
    z = np.arange(4097, dtype="<u2")
    e.split(z, dict(val=z[1024:1537]), 2, 2)
    with pytest.raises(AssertionError):
        e.split(z, dict(val=z[:513]), 2, 2)
    if (e.DATA / "train.bin").exists():
        train, cal, val = e.dataset(e.ev.read(e.V8))
        assert len(train) - 1 == 2097152 and len(cal) - 1 == 32768
        assert {s: len(z) - 1 for s, z in val.items()} == e.DOMAINS


def test_verdict():
    def row(x):
        return {s: dict(ce=x) for s in e.DOMAINS}

    rows = {"A2": row(0)}
    for b in e.BUDGETS:
        for p in [*e.STUDENTS, *e.TEACHERS, "position", "shuffle"]:
            rows[p + "_" + b] = row(
                0.02 if p in e.STUDENTS else 0.0151 if p in e.TEACHERS else 0.021
            )
    assert all(x["passed"] for x in e.verdict(rows).values())
    rows["linear_margin_1.98"]["general"]["ce"] = 0.021
    assert e.verdict(rows)["linear_margin"]["tests"] == [False, False, False]


def test_saved():
    path = e.ROOT / "results.json"
    if path.exists():
        obj = e.ev.read(path)
        e.validate(obj)
        for f, h in obj["sha256"].items():
            if not f.endswith(".pt"):
                assert e.sha(e.Path(f)) == h
