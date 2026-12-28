"""Run with python -B -m pytest -q -p no:cacheprovider test_step_c.py."""

import inspect
import itertools
import json

import numpy as np
import pytest
import torch

from calibrate import MODES, rank
from evaluate_c import (
    SETS,
    aggregate,
    criteria,
    datasets,
    dynamic,
    position,
    shuffled,
    stats,
    verify,
)
from fit import original, shorten, training
from local_gate import CKPT, OUT, Gate, body, load, objective, rollout, sr


needs_body = pytest.mark.skipif(
    not any((OUT.parent / "A").glob("VariableLooped-*.pt")),
    reason="Requires Step A trained weights",
)
needs_router = pytest.mark.skipif(
    not any(CKPT.glob("*.pt")),
    reason="Requires trained router artifacts",
)


@pytest.fixture(scope="module")
def data():
    torch.set_num_threads(2)
    return original()


def independent(x):
    """Work backwards to the last SET, execute only its suffix."""
    assert np.all(x[:, 0] < sr.N) and np.all(x[:, -1] == sr.QUERY)
    is_set = (x >= sr.SET) & (x < sr.OP)
    assert is_set.any(1).all()
    depth = is_set[:, ::-1].argmax(1) - 1
    last = x.shape[1] - 2 - depth
    v = x[np.arange(len(x)), last] - sr.SET
    for j in range(1, x.shape[1] - 1):
        use = j > last
        v[use] = sr.TABLE[x[use, j] - sr.OP, v[use]]
    return v, depth


@pytest.mark.parametrize("cut", [0, 1, 2])
def test_shift_preserves_answer_depth_and_suffix(data, cut):
    for x, y, d in data.values():
        z = shorten(x, cut)
        assert z.shape[1] == sr.T - cut
        np.testing.assert_array_equal(z[:, 0], x[:, 0])
        np.testing.assert_array_equal(z[:, 1:], x[:, 1 + cut :])
        a, depth = independent(z)
        np.testing.assert_array_equal(a, y[:, -1])
        np.testing.assert_array_equal(depth, d)


def test_fresh_ood(data):
    splits = datasets(data)
    x, y, d = splits["ood5"]
    a, depth = independent(x)
    assert len(set(map(bytes, x))) == len(x) == 8192
    assert np.all(depth == 5) and np.array_equal(depth, d)
    assert np.array_equal(a, y)
    for z, _, _ in data.values():
        assert not set(map(bytes, x)).intersection(map(bytes, z))


@pytest.mark.parametrize("mode", MODES)
def test_train_labels_and_separation(data, mode):
    pools = training(data, mode)
    assert [x.shape[1] for x, _ in pools] == ([10] if mode == "fixed" else [10, 9, 8])
    x, y, d = data["train"]
    corrupted = {**data, "train": (x, y.copy(), d + 100)}
    corrupted["train"][1][:, :-1] = -1
    for (xx, answer), (other, yy) in zip(pools, training(corrupted, mode), strict=True):
        assert np.array_equal(xx, other) and np.array_equal(yy, answer)
        assert answer.ndim == 1 and np.array_equal(independent(xx)[0], answer)
        for split in ("val", "test"):
            held = shorten(data[split][0], sr.T - xx.shape[1])
            assert not set(map(bytes, held)).intersection(map(bytes, xx))


@pytest.mark.parametrize("seed", sr.SEEDS)
@needs_body
def test_frozen_body_and_router_update(seed, data):
    m = body(seed, "cpu")
    assert not m.training and not any(t.requires_grad for t in m.parameters())
    before = {k: v.clone() for k, v in m.state_dict().items()}
    gate = Gate()
    initial = [v.detach().clone() for v in gate.parameters()]
    opt = torch.optim.AdamW(gate.parameters(), lr=0.003)
    x, y, _ = data["train"]
    logits, k = rollout(m, torch.from_numpy(x[:48]), gate, temperature=1.0)
    loss = objective(logits, torch.from_numpy(y[:48, -1]), k, 0.025)
    assert torch.count_nonzero(
        torch.autograd.grad(
            logits.square().mean(), gate.net[-1].weight, retain_graph=True
        )[0]
    )
    loss.backward()
    opt.step()
    assert all(p.grad is None for p in m.parameters())
    assert all(torch.equal(before[key], v) for key, v in m.state_dict().items())
    assert any(not torch.equal(a, b) for a, b in zip(initial, gate.parameters()))


def test_final_ce_and_uniform_cost_only():
    logits = torch.randn(11, sr.N, requires_grad=True)
    y = torch.arange(11) % sr.N
    k = torch.rand(11, 10, requires_grad=True)
    loss = objective(logits, y, k, 0.025)
    torch.testing.assert_close(
        loss, -logits.log_softmax(1)[range(len(y)), y].mean() + 0.025 * k.mean()
    )
    (g,) = torch.autograd.grad(loss, k)
    torch.testing.assert_close(
        g, torch.full_like(k, 0.025 / k.numel()), atol=1e-9, rtol=0
    )
    assert list(inspect.signature(Gate.forward).parameters) == ["self", "h"]


@pytest.mark.parametrize("seed", sr.SEEDS)
@pytest.mark.parametrize("mode", MODES)
@needs_router
def test_pointwise_no_future_leak(seed, mode, data):
    m, g, tau = load(CKPT / f"{mode}-{seed}.pt")
    z = torch.randn(7, 10, 64, requires_grad=True)
    (jac,) = torch.autograd.grad(g(z)[3, 5], z)
    assert torch.count_nonzero(jac[3, 5])
    jac[3, 5] = 0
    assert not torch.count_nonzero(jac)
    torch.testing.assert_close(g(z), g(z.flatten(0, 1)).reshape(7, 10))
    x = torch.from_numpy(data["val"][0][:24])
    log = []
    _, k = rollout(m, x, g, tau, trace=log)
    for stop in range(1, sr.T):
        changed = x.clone()
        changed[:, stop:] = (x[:, stop:] + 3) % len(sr.VOCAB)
        other = []
        _, kk = rollout(m, changed, g, tau, trace=other)
        assert torch.equal(k[:, :stop], kk[:, :stop])
        for p, q in zip(log, other, strict=True):
            for a, b in zip(p, q, strict=True):
                assert torch.equal(a[:, :stop], b[:, :stop])
    for i in range(1, 4):
        original_depth = m.depth.clone()
        m.depth[i:] += 10
        later = []
        rollout(m, x, g, tau, trace=later)
        for p, q in zip(log[:i], later[:i], strict=True):
            assert all(torch.equal(a, b) for a, b in zip(p, q))
        m.depth.copy_(original_depth)
    for (h, _, live), (next_h, _, next_live) in itertools.pairwise(log):
        assert torch.all(next_live <= live)
        assert torch.equal(h[live == 0], next_h[live == 0])


@pytest.mark.parametrize("t", [8, 9, 10])
def test_matched_controls(t):
    for total in [17 * t, 17 * t + 1, 17 * t * 2 - 1, 17 * t * 4]:
        for aligned in [True, False]:
            k = position((17, t), total, 42, aligned)
            assert k.sum() == total
            assert np.array_equal(shuffled(k, 42).sum(0), k.sum(0))


def test_threshold_limits_and_failure_detection():
    def cell(k, delta):
        return {"mean_k": k, "delta_pt": delta}

    metrics = {
        s: {"fixed": {key: cell(1.8, -1.0) for key in ("all", "4")}} for s in SETS
    }
    metrics["ood5"]["fixed"]["5"] = cell(1.8, -2.0)
    assert all(criteria(metrics, "fixed").values())
    metrics["short1"]["fixed"]["4"] = cell(1.8, -1.0001)
    assert not criteria(metrics, "fixed")["passed"]
    metrics["short1"]["fixed"]["4"] = cell(1.8, -1.0)
    metrics["ood5"]["fixed"]["all"] = cell(1.80001, -2.0)
    assert not criteria(metrics, "fixed")["strict_passed"]
    metrics["ood5"]["fixed"]["5"] = cell(1.8, -2.001)
    assert not criteria(metrics, "fixed")["passed"]


@needs_router
def test_val_selection_and_seal():
    lock = verify()
    for key, entry in lock["runs"].items():
        val = json.loads((OUT / f"val-{key}.json").read_text())
        assert entry["choice"] == val["choice"] == min(val["table"], key=rank)
        ck = torch.load(CKPT / f"{key}.pt", map_location="cpu", weights_only=True)
        assert (
            ck["val"] == entry["choice"] and ck["threshold"] == ck["val"]["threshold"]
        )


@needs_router
def test_saved_metrics_controls_and_decisions():
    report = json.loads((OUT / "results.json").read_text())
    assert report["selection"] == verify()
    assert report["summary"] == aggregate(report["runs"])
    for run in report["runs"]:
        for mode in MODES:
            assert run["gates"][mode] == criteria(run["metrics"], mode)
        for name, res in run["metrics"].items():
            with np.load(OUT / f"{name}-{run['seed']}.npz") as z:
                for method, expected in res.items():
                    assert (
                        stats(
                            z[method + "_pred"],
                            z[method + "_k"],
                            z["answer"],
                            z["depth"],
                            z["fixed4_pred"],
                        )
                        == expected
                    )
                for mode in MODES:
                    k = z[mode + "_k"]
                    for label in ["_position", "_aligned", "_shuffle"]:
                        assert k.sum() == z[mode + label + "_k"].sum()
                    assert np.array_equal(
                        shuffled(k, run["seed"]), z[mode + "_shuffle_k"]
                    )


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS replay")
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("seed", sr.SEEDS)
@needs_router
def test_checkpoint_replay(mode, seed):
    policy = load(CKPT / f"{mode}-{seed}.pt", "mps")
    for name in SETS:
        with np.load(OUT / f"{name}-{seed}.npz") as z:
            pred, k = dynamic(*policy, z["x"][:256])
            assert np.array_equal(pred, z[mode + "_pred"][:256])
            assert np.array_equal(k, z[mode + "_k"][:256])


@needs_body
def test_ste_matches_hard_forward(data):
    m = body(42, "cpu")
    g = Gate()
    x = torch.from_numpy(data["val"][0][:32])
    for threshold in (-1.0, 0.95, 2.0):
        logits, k = rollout(m, x, g, threshold)
        train_logits, train_k = rollout(m, x, g, threshold, temperature=0.8)
        torch.testing.assert_close(k, train_k, atol=0, rtol=0)
        torch.testing.assert_close(logits, train_logits, atol=1e-5, rtol=1e-5)


def test_published_metrics_and_selection():
    from local_gate import digest

    report = json.loads((OUT / "results.json").read_text())
    lock = json.loads((OUT / "locked.json").read_text())
    assert report["selection"] == lock
    assert report["summary"] == aggregate(report["runs"])
    for key, entry in lock["runs"].items():
        path = OUT / f"val-{key}.json"
        assert digest(path) == entry["val_file_sha256"]
        val = json.loads(path.read_text())
        assert entry["choice"] == min(val["table"], key=rank)
    for run in report["runs"]:
        for mode in MODES:
            assert run["gates"][mode] == criteria(run["metrics"], mode)


def test_val_only_rank():
    a = {"k": 1.7, "hard": 99.0, "all": 99.0, "ce": 0.1}
    assert rank(a) == rank({**a, "test": 0, "short1": 0, "short2": 0, "ood5": 0})
    assert rank(a) < rank({**a, "k": 1.78, "hard": 100.0})
