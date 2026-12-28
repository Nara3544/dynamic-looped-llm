"""Independent data, causality, calibration and budget checks."""

import inspect
import itertools
import json

import numpy as np
import pytest
import torch

from phase23_content_depth.controls import (
    PROFILES,
    apply_plan,
    fixed_plan,
    frontier,
    shortlist,
    shuffled_plan,
)
from phase23_content_depth.evaluate import (
    MATCHED,
    checks,
    count_groups,
    pair_indices,
    predict,
    restore,
)
from phase23_content_depth.fit import rank, validate
from phase23_content_depth.model import load, prior
from phase23_content_depth.tasks import (
    FIRST,
    HERE,
    OPS,
    QUERY,
    SEEDS,
    SIZES,
    TABLE,
    N,
    T,
    audit,
    splits,
)


def require_files(*paths):
    for path in paths:
        if not path.is_file():
            pytest.skip(f"Regenerate content-depth artifact {path.name}")


def require_model(seed, device="mps"):
    require_files(HERE / f"body-{seed}.pt", HERE / f"selected-{seed}.pt")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("Requires Apple MPS")


@pytest.fixture(scope="module")
def data():
    torch.set_num_threads(2)
    return splits()


def test_exact_token_separation(data):
    assert audit(data) == json.loads((HERE / "data.json").read_text())
    rows = [set(map(tuple, x)) for x, _, _ in data.values()]
    for a, b in itertools.combinations(rows, 2):
        assert a.isdisjoint(b)
    assert [len(s) for s in rows] == list(SIZES.values())


@pytest.mark.parametrize("split", SIZES)
def test_positions_and_interpreter(split, data):
    x, y, d = data[split]
    assert x.shape == (SIZES[split], 6)
    assert (x[:, -1] == QUERY).all()
    assert np.array_equal(x < FIRST, np.broadcast_to(np.arange(T) == 0, x.shape))
    assert ((x[:, 1:-1] >= FIRST) & (x[:, 1:-1] < QUERY)).all()
    assert np.all(np.sort(TABLE, axis=1) == np.arange(N))
    assert np.all(TABLE != np.arange(N))
    assert np.all(np.bincount(d)[1:] == len(x) // 4)
    for row, states, depth in zip(x, y, d, strict=True):
        mode, state = divmod(row[0], N)
        assert states[0] == state
        steps = 0
        for op, after in zip(row[1:-1], states[1:-1], strict=True):
            if (op - FIRST) // OPS == mode:
                state = TABLE[op - FIRST, state]
                steps += 1
            assert after == state
        assert states[-1] == state and steps == depth
    assert np.array_equal((np.diff(y, axis=1) != 0).sum(1), d)
    i, j = pair_indices(x, d)
    assert len(i) == len(j) == len(x) // 4
    assert np.array_equal(x[i, 1:], x[j, 1:])
    assert np.array_equal(x[i, 0] ^ N, x[j, 0])


def record(seed):
    return next(
        row
        for row in json.loads((HERE / "selection.json").read_text())
        if row["seed"] == seed
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_freeze_and_gradient(seed, data):
    require_files(HERE / f"body-{seed}.pt")
    body = load(HERE / f"body-{seed}.pt", device="cpu")
    assert all(not p.requires_grad for p in body.parameters())
    assert not body.training
    gate = prior.Gate()
    x, y, _ = data["train"]
    z, k = prior.rollout(body, torch.from_numpy(x[:64]), gate, temperature=1.0)
    loss = prior.objective(z, torch.from_numpy(y[:64, -1]), k, 0.3)
    loss.backward()
    assert all(p.grad is None for p in body.parameters())
    assert gate.net[-1].weight.grad.abs().sum() > 0


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_prefix_logits_probabilities_counts(seed, device, data):
    require_model(seed, device)
    model, gate, tau = restore(record(seed), device)
    assert list(inspect.signature(prior.Gate.forward).parameters) == ["self", "h"]
    x = torch.from_numpy(data["val"][0][:128]).to(device)
    trace = []
    z, k = prior.rollout(model, x, gate, tau, trace=trace)
    logits = apply_plan(model, x, k)
    assert torch.equal(z, logits[:, -1])
    assert all(torch.all(b[2] <= a[2]) for a, b in itertools.pairwise(trace))
    for cut in range(1, T):
        other = x.clone()
        other[:, cut:] = (other[:, cut:] + 3) % (QUERY + 1)
        changed = []
        _, kk = prior.rollout(model, other, gate, tau, trace=changed)
        assert torch.equal(k[:, :cut], kk[:, :cut])
        assert torch.equal(logits[:, :cut], apply_plan(model, other, kk)[:, :cut])
        for a, b in zip(trace, changed, strict=True):
            for u, v in zip(a, b, strict=True):
                assert torch.equal(u[:, :cut], v[:, :cut])
            assert torch.equal(a[1][:, :cut].sigmoid(), b[1][:, :cut].sigmoid())
        assert np.array_equal(
            count_groups(x.cpu().numpy())[:, :cut],
            count_groups(other.cpu().numpy())[:, :cut],
        )
    if device == "cpu":
        h = torch.randn(4, T, 64, requires_grad=True)
        grad = torch.autograd.grad(gate(h)[1, 2], h)[0]
        assert grad[1, 2].abs().sum() > 0
        grad[1, 2] = 0
        assert not grad.count_nonzero()
        for step in (1, 2, 3):
            old = model.depth.clone()
            model.depth[step:] += 1.0
            later = []
            prior.rollout(model, x, gate, tau, trace=later)
            model.depth.copy_(old)
            for a, b in zip(trace[:step], later[:step], strict=True):
                assert all(torch.equal(u, v) for u, v in zip(a, b, strict=True))


@pytest.mark.parametrize("seed", SEEDS)
def test_val_selection(seed):
    ste = json.loads((HERE / f"val-{seed}.json").read_text())
    policy = json.loads((HERE / f"policy-{seed}.json").read_text())
    assert len(ste["history"]) == 135 and len(policy) == 84
    fixed = ste["forced_val"]["4"]
    assert min(ste["history"], key=lambda r: rank(r, fixed)) == ste["best"]
    locked = record(seed)
    marginal = json.loads((HERE / f"marginal-{seed}.json").read_text())
    search = json.loads((HERE / f"search-{seed}.json").read_text())
    assert len(marginal) == 56 and len(search) == 45
    assert (
        min(
            [dict(ste["best"], file=f"gate-{seed}.pt"), *policy, *marginal, *search],
            key=lambda r: rank(r, fixed),
        )
        == locked["best"]
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_val_replay(seed, data):
    require_model(seed)
    locked = record(seed)
    body, gate, tau = restore(locked)
    x, y, d = data["val"]
    actual = validate(body, gate, (torch.from_numpy(x).to("mps"), y, d), tau)
    for key, value in actual.items():
        np.testing.assert_allclose(value, locked["best"][key], rtol=0, atol=1e-6)


def test_budget_boundaries():
    fr = frontier(np.zeros((len(PROFILES), 4), dtype=int), "overall")
    n = 11
    for total in range(n * T, n * T * 4 + 1):
        k = fixed_plan(fr, n, total, 42)
        assert k.sum() == total and k.min() >= 1 and k.max() <= 4


@pytest.mark.parametrize("seed", SEEDS)
def test_screen_and_total_budget(seed):
    require_files(HERE / f"grid-{seed}.npz", HERE / f"test-{seed}.npz")
    with (
        np.load(HERE / f"grid-{seed}.npz") as g,
        np.load(HERE / f"test-{seed}.npz") as z,
    ):
        for stage, next_stage, keep in (
            ("screen", "semifinal", 8),
            ("semifinal", "scores", 3),
        ):
            assert np.array_equal(
                shortlist(g[stage], keep), np.flatnonzero(g[next_stage][:, 0] >= 0)
            )
        assert (g["screen"] >= 0).all()
        k = z["router_k"]
        for name, obj in [("position", "overall"), ("position_hard", "hard")]:
            fr = frontier(g["scores"], obj)
            assert np.array_equal(fixed_plan(fr, len(k), k.sum(), seed), z[name + "_k"])
        assert np.array_equal(shuffled_plan(k, seed), z["shuffle_k"])
        for name in MATCHED:
            assert z[name + "_k"].sum() == k.sum()


@pytest.mark.parametrize("seed", SEEDS)
def test_saved_replay(seed, data):
    require_model(seed)
    require_files(HERE / f"test-{seed}.npz")
    body, gate, tau = restore(record(seed))
    results = json.loads((HERE / "results.json").read_text())
    row = next(v for v in results["runs"] if v["seed"] == seed)
    x, y, d = data["test"]
    with np.load(HERE / f"test-{seed}.npz") as z:
        assert np.array_equal(z["x"], x) and np.array_equal(z["y"], y[:, -1])
        for name, m in row["methods"].items():
            plan = z[name + "_k"]
            pred, k = (
                predict(body, x, gate, tau)
                if name == "router"
                else predict(body, x, plan=plan)
            )
            assert np.array_equal(k, plan) and np.array_equal(pred, z[name + "_pred"])
            for mask, t in zip(
                [d > 0, *[d == j for j in range(1, 5)]],
                [m["overall"], *m["depth"]],
                strict=True,
            ):
                assert t["updates"] == int(k[mask].sum())
                assert t["k"] == k[mask].mean()
                assert t["acc"] == 100 * (pred[mask] == y[mask, -1]).mean()
    assert (
        checks({int(k): v for k, v in row["forced"].items()}, row["methods"])["passed"]
        == row["passed"]
    )


def test_counterfactual_labels(data):
    require_files(HERE / "body-42.pt")
    from phase23_content_depth.marginal import action_values

    model = load(HERE / "body-42.pt", device="cpu")
    x, y, _ = data["train"]
    x, y = torch.from_numpy(x[:8]), torch.from_numpy(y[:8, -1])
    k = torch.randint(1, 5, x.shape)
    q = action_values(model, x, y, k, 0.55)
    for j in range(T):
        for v in range(1, 5):
            plan = k.clone()
            plan[:, j] = v
            logits = apply_plan(model, x, plan)[:, -1]
            expected = (
                torch.nn.functional.cross_entropy(logits, y, reduction="none")
                + 0.55 * v / T
            )
            torch.testing.assert_close(q[:, j, v - 1], expected, atol=2e-5, rtol=1e-5)


@pytest.mark.parametrize("seed", SEEDS)
def test_forced_and_pair_audit(seed, data):
    require_model(seed)
    require_files(HERE / f"test-{seed}.npz")
    from phase23_content_depth.train import forced

    row = next(
        r
        for r in json.loads((HERE / "results.json").read_text())["runs"]
        if r["seed"] == seed
    )
    body, _, _ = restore(record(seed))
    assert forced(body, data["test"]) == {int(k): v for k, v in row["forced"].items()}
    x, y, d = data["test"]
    i, j = pair_indices(x, d)
    with np.load(HERE / f"test-{seed}.npz") as z:
        k = z["router_k"]
        assert np.array_equal(
            np.array(row["count_rule"])[count_groups(x)], z["count_k"]
        )
        assert 100 * (k == z["count_k"]).mean() == row["count_agreement"]
        pair = row["mode_pairs"]
        delta = (k[j] - k[i]).sum(1)
        assert [pair["increase"], pair["same"], pair["decrease"]] == [
            int((delta > 0).sum()),
            int((delta == 0).sum()),
            int((delta < 0).sum()),
        ]
        for name, m in row["methods"].items():
            assert m["overall"]["correct"] == sum(
                item["correct"] for item in m["depth"]
            )
            assert m["overall"]["updates"] == sum(
                item["updates"] for item in m["depth"]
            )
            assert m["overall"]["correct"] == int((z[name + "_pred"] == y[:, -1]).sum())


def test_reported_criteria():
    result = json.loads((HERE / "results.json").read_text())
    assert [r["seed"] for r in result["runs"]] == list(SEEDS)
    for row in result["runs"]:
        methods = row["methods"]
        forced = {int(k): v for k, v in row["forced"].items()}
        for key, value in checks(forced, methods).items():
            assert row[key] == value
        assert row["mode_pairs"]["increase"] == row["mode_pairs"]["n"] == 2048
        for name in MATCHED:
            assert (
                methods[name]["overall"]["updates"]
                == methods["router"]["overall"]["updates"]
            )
    assert result["passed"] == all(r["passed"] for r in result["runs"])
