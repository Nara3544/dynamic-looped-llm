from unittest.mock import patch
import numpy as np
import torch
import contextlib
from phase1_lm_gate import core
from phase1_lm_gate import experiment as v7
from phase1_rezero import evaluate as ev
from phase1_rezero.test_model import make
from phase1_rezero.verdict import verdict, DOMAINS, BUDGETS


def test_mixed_and_prefix():
    _, _, m, _, _, _ = make()
    m.eval().requires_grad_(False)
    m.alpha.copy_(torch.tensor([-0.2, 0.3]))
    x = torch.randint(128, (2, 512))
    with patch.object(core, "step", ev.step):
        core.check(m, x[:, :64], x[:, :64])
        for q in BUDGETS.values():
            th = [-0.21, -0.15, -0.07]
            core.prefix(m, x, "margin", q, th)
            _, d = core.run(m, x, "margin", q, th)
            assert all(((d > i).sum(1) == n).all() for i, n in enumerate(q, 1))
    assert core.step is not ev.step


def test_scoring_tail(monkeypatch):
    _, _, m, _, _, _ = make()
    m.eval().requires_grad_(False)
    m.alpha.copy_(torch.tensor([-0.03, 0.01]))

    def batches(z, size=8):
        for i in range(0, len(z) - 1, 512):
            a = torch.tensor(z[i : i + 513].astype("int64"))[None]
            yield a[:, :-1], a[:, 1:]

    for module in (ev, v7):
        monkeypatch.setattr(module, "batches", batches)
        monkeypatch.setattr(module, "amp", contextlib.nullcontext)
    for name in ("tensor", "zeros"):

        def cpu(*args, fn=getattr(torch, name), **kw):
            if kw.get("device") == "cuda":
                kw["device"] = "cpu"
            return fn(*args, **kw)

        monkeypatch.setattr(torch, name, cpu)
    with patch.object(core, "step", ev.step):
        cal = np.random.default_rng(3).integers(0, 128, size=1025)
        gains = ev.gain_table(m, cal)
        for q in BUDGETS.values():
            th = v7.calibrate(m, "margin", cal, q)
            pos = ev.position_mask(gains, q)
            patterns = np.stack([pos.numpy(), pos.numpy()[::-1]])
            for t in (1, 76, 257, 511):
                z = np.random.default_rng(t).integers(0, 128, size=513 + t)
                h = []
                for method in ("margin", "position", "shuffle"):
                    a, b = ev.score_pair(m, z, method, q, th, gains, pos, patterns)
                    assert a["n"] == b["n"] == 512 + t
                    h.append(b["counts"])
                assert h[0] == h[1] == h[2]


def test_verdict():
    def row(ce):
        return {s: dict(ce=ce) for s in DOMAINS}

    c = {"2": row(0.015), "3": row(0.0), "4": row(0.005)}
    for q in BUDGETS:
        for method in ("margin", "position", "shuffle"):
            c[method + "_" + q] = row(0.02 if method == "margin" else 0.021)
    obj = dict(A={"rows": {"2": row(0.0)}}, C={"rows": c})
    assert verdict(obj)["passed"]
    for i, tag in enumerate(("2", "4", "margin_1.98", "position_1.60"), 1):
        rec = c[tag]["classic_phil"]
        v = rec["ce"]
        rec["ce"] = 0.02 if i == 4 else v + 0.00001
        assert not verdict(obj)["tests"][str(i)]["passed"]
        rec["ce"] = v
