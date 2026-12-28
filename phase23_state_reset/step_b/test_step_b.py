"""Run with python -B -m pytest -q -p no:cacheprovider test_step_b.py."""

import itertools
import json

import numpy as np
import pytest
import torch

import experiment as exp
from router import OUT, A, body, data, digest, fit, rollout, sr, targets


needs_body = pytest.mark.skipif(
    not any((OUT.parent / "A").glob("VariableLooped-*.pt")),
    reason="Requires Step A trained weights",
)
needs_router = pytest.mark.skipif(
    not any(OUT.glob("router-*.pt")),
    reason="Requires trained router artifacts",
)


@pytest.fixture(scope="module")
def splits():
    torch.set_num_threads(2)
    return data()


def test_split_identity(splits):
    meta = json.loads((A / "data.json").read_text())
    assert sr.audit(splits) == meta
    assert not any(meta["intersections"].values())


@pytest.mark.parametrize("seed", sr.SEEDS)
@needs_body
def test_frozen_through_update(splits, seed):
    m = body(seed, "cpu")
    before = {key: t.clone() for key, t in m.state_dict().items()}
    assert not m.training and not any(p.requires_grad for p in m.parameters())
    router = fit(m, tuple(a[:512] for a in splits["train"]), seed, steps=3)
    assert all(p.grad is None for p in m.parameters())
    assert all(torch.equal(before[k], v) for k, v in m.state_dict().items())
    assert all(
        any(
            p.grad is not None and torch.count_nonzero(p.grad)
            for p in head.parameters()
        )
        for head in router
    )


@pytest.mark.parametrize("seed", sr.SEEDS)
@needs_router
def test_causal_every_gate_and_training_label(splits, seed):
    m, router = exp.load(seed, "cpu")
    x = torch.from_numpy(splits["val"][0][:32])
    tau = json.loads((OUT / f"val-{seed}.json").read_text())["tau"]
    log = []
    _, k = rollout(m, x, router=router, tau=tau, log=log)
    states = torch.from_numpy(sr.execute(x.numpy()))
    for stop in range(1, sr.T):
        other = x.clone()
        other[:, stop:] = (other[:, stop:] + 1) % len(sr.VOCAB)
        new = []
        _, changed = rollout(m, other, router=router, tau=tau, log=new)
        assert torch.equal(k[:, :stop], changed[:, :stop])
        for (h, p, a), (hh, pp, aa) in zip(log, new, strict=True):
            for l, r in ((h, hh), (p, pp), (a, aa)):
                torch.testing.assert_close(l[:, :stop], r[:, :stop], rtol=0, atol=0)
            new_states = states.clone()
            new_states[:, stop:] = (states[:, stop:] + 1) % sr.N
            assert torch.equal(
                targets(m, h, states)[:, :stop], targets(m, hh, new_states)[:, :stop]
            )
    for (h, _, active), (hh, _, later) in itertools.pairwise(log):
        assert torch.equal(h[~active], hh[~active])
        assert not (later & ~active).any()


@pytest.mark.parametrize("k", [1, 2, 3, 4])
@needs_body
def test_forced_matches_unmodified_step_a(splits, k):
    m = body(42, "cpu")
    x = torch.from_numpy(splits["val"][0][:32])
    out, counts = rollout(m, x, schedule=torch.full_like(x, k))
    assert torch.all(counts == k)
    torch.testing.assert_close(out, m(x, k)[:, -1], rtol=0, atol=0)


@needs_router
def test_router_only_consumes_current_iteration(splits):
    m, router = exp.load(42, "cpu")
    x = torch.from_numpy(splits["val"][0][:32])
    before = []
    rollout(m, x, router=router, tau=0.5, log=before)
    for i in (1, 2, 3):
        saved = m.depth.clone()
        m.depth[i:].add_(torch.randn_like(m.depth[i:]) * 20)
        after = []
        rollout(m, x, router=router, tau=0.5, log=after)
        for a, b in zip(before[:i], after[:i], strict=True):
            assert all(torch.equal(u, v) for u, v in zip(a, b, strict=True))
        m.depth.copy_(saved)


def test_validation_has_no_test_dependency(monkeypatch, splits):
    val = splits["val"]

    def forbidden(*args, **kwargs):
        pytest.fail("calibration tried to access other splits")

    monkeypatch.setattr(exp, "data", forbidden)
    monkeypatch.setattr(sr, "splits", forbidden)

    def mock_predict(m, x, *, router=None, tau=None, schedule=None):
        assert x is val[0]
        k = (
            schedule
            if schedule is not None
            else exp.constant(len(x), [2 if tau == exp.TAUS[1] else 1] * sr.T)
        )
        answer = val[1][:, -1]
        return (
            answer if schedule is not None or tau == exp.TAUS[1] else (answer + 1) % 8
        ), k

    monkeypatch.setattr(exp, "predict", mock_predict)
    monkeypatch.setattr(exp, "digest", lambda _: "dummy")
    result = exp.validate(None, torch.nn.Identity(), val, 42)
    assert result["tau"] == exp.TAUS[1]


def test_position_and_shuffle_all_budgets():
    profiles = {str(p.sum()): p.tolist() for p in exp.grid()}
    assert set(map(int, profiles)) == set(range(10, 41))
    n = 17
    for total in range(10 * n, 40 * n + 1):
        k, lo, hi = exp.position(n, total, profiles, 42)
        assert int(k.sum()) == total
        assert np.all((1 <= k) & (k <= 4))
        assert np.all((k == lo).all(1) | (k == hi).all(1))
        assert len(np.unique(k, axis=0)) == 1 + (total % n != 0)
        perm = exp.shuffled(k, 42)
        assert sorted(map(tuple, k)) == sorted(map(tuple, perm))


def test_oracle_uses_only_set_location(splits):
    x, _, d = splits["val"]
    change = np.where((x >= sr.SET) & (x < sr.OP), sr.SET, sr.OP)
    a, b = exp.oracle(x)
    c, e = exp.oracle(change)
    assert np.array_equal(a, c) and np.array_equal(b, e)
    assert np.array_equal(a[:, 7], np.maximum(1, d - 1))
    assert a.mean() == 1.1 and b.mean() == 1.75


def test_gate_edges():
    assert all(exp.gates(2, -1, -1, 2, 2).values())
    for i in range(5):
        args = [2, -1, -1, 2, 2]
        args[i] += 0.0001 if i == 0 else -0.0001
        assert not all(exp.gates(*args).values())


@pytest.mark.parametrize("seed", sr.SEEDS)
@needs_router
def test_locked_val_test_replay(seed, splits):
    config = json.loads((OUT / f"val-{seed}.json").read_text())
    assert exp.select(config["grid"]) == config["selection"]
    assert config["selection"]["tau"] == config["tau"]
    assert config["router_sha256"] == digest(OUT / f"router-{seed}.pt")
    result = json.loads((OUT / "results.json").read_text())
    row = next(r for r in result["runs"] if r["seed"] == seed)
    assert row["val"] == config
    assert exp.aggregate(result["runs"])["gate"] == result["gate"]
    with np.load(OUT / f"test-{seed}.npz") as z:
        k = z["router_k"]
        pos = exp.position(len(k), int(k.sum()), config["profiles"], seed)[0]
        assert np.array_equal(pos, z["position_k"])
        assert np.array_equal(exp.shuffled(k, seed), z["shuffle_k"])
        assert np.array_equal(exp.shuffled(k, seed, z["depth"]), z["within_depth_k"])
        assert np.array_equal(
            exp.position_mix(len(k), int(k.sum()), config, seed), z["position_mix_k"]
        )
        assert (
            k.sum()
            == z["position_mix_k"].sum()
            == pos.sum()
            == z["shuffle_k"].sum()
            == z["set_matched_k"].sum()
        )
        for name in exp.METHODS + exp.EXTRAS:
            assert row["metrics"][name] == exp.metrics(
                z[name + "_pred"], z[name + "_k"], splits["test"]
            )
        with np.load(A / f"VariableLooped-{seed}-test.npz") as a:
            assert np.array_equal(a["pred"][:, 3], z["fixed4_pred"])


@pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS replay requires Apple Silicon"
)
@pytest.mark.parametrize("seed", sr.SEEDS)
@needs_router
def test_mps_locked_prediction(splits, seed):
    config = json.loads((OUT / f"val-{seed}.json").read_text())
    m, router = exp.load(seed, "mps")
    pred, k = exp.predict(m, splits["test"][0], router=router, tau=config["tau"])
    with np.load(OUT / f"test-{seed}.npz") as z:
        np.testing.assert_array_equal(k, z["router_k"])
        np.testing.assert_array_equal(pred, z["router_pred"])
