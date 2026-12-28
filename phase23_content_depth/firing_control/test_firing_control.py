"""Checks on the frozen artifacts and independent reconstruction of selection."""

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import torch

from phase23_content_depth.firing_control import experiment as e


def require_replay(seed, *arrays):
    if not torch.backends.mps.is_available():
        pytest.skip("Requires Apple MPS")
    for path in [e.HERE / f"body-{seed}.pt", e.HERE / f"selected-{seed}.pt", *arrays]:
        if not path.is_file():
            pytest.skip(f"Regenerate content-depth artifact {path.name}")


@pytest.fixture(scope="module")
def setup():
    records, data = e.setup()
    result = json.loads((e.OUT / "results.json").read_text())
    assert result["checkpoints"] == records
    assert result["runs"] and len(result["runs"]) == len(e.SEEDS)
    return records, data, result


@pytest.mark.parametrize("i", range(3))
def test_validation_only_selection(setup, i, monkeypatch):
    records, data, result = setup
    seed = e.SEEDS[i]
    expected = result["runs"][i]["selection"]
    assert json.loads((e.OUT / "tables.json").read_text())[i] == expected
    x, y, _ = data["val"]
    require_replay(seed, e.OUT / f"val-{seed}.npz")
    model, gate, tau = e.restore(records[i])
    _, k = e.predict(model, x, gate, tau)
    groups = e.count_groups(x)
    mode = e.count_rule(x, k)
    assert mode.tolist() == expected["mode"]
    with np.load(e.OUT / f"val-{seed}.npz") as z:
        tables, pairs = z["tables"], z["pairs"]
        assert np.array_equal(tables, e.candidates(mode, groups))
        assert len(tables) == 742 and (np.sum(tables != mode, axis=1) <= 2).all()
        costs = tables @ np.bincount(groups.ravel(), minlength=16)
        assert np.array_equal(costs, z["costs"])
        assert np.array_equal(np.unique(pairs[:, :2]), z["scored"])
        correct, agreement = z["correct"], z["agreement"]

    def score(pair):
        a, b, group = map(int, pair)
        assert np.array_equal(tables[b] - tables[a], np.arange(16) == group)
        assert costs[a] <= k.sum() <= costs[b]
        p = Fraction(int(k.sum() - costs[a]), int(costs[b] - costs[a]))
        return tuple(
            (1 - p) * int(arr[a]) + p * int(arr[b]) for arr in [correct, agreement]
        )

    lo, hi, key = max(pairs, key=score)
    assert [lo, hi, key] == [expected["low_id"], expected["high_id"], expected["group"]]
    for index in [lo, hi]:
        plan = tables[index][groups]
        pred, _ = e.predict(model, x, plan=plan)
        assert correct[index] == (pred == y[:, -1]).sum()
        assert agreement[index] == (k == plan).sum()

    # Run the real selector with no access to test, results or prior score files.
    # Reuse only the val scores verified above to avoid repeating the GPU grid.
    def cached(body, inputs, labels, keys, grid, ids):
        assert np.array_equal(inputs, x) and np.array_equal(labels, y[:, -1])
        assert np.array_equal(keys, groups) and np.array_equal(grid, tables)
        assert np.array_equal(ids, np.unique(pairs[:, :2]))
        return correct

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected file or split access during selection")

    monkeypatch.setattr(e, "restore", lambda record: (model, gate, tau))
    monkeypatch.setattr(e, "score_tables", cached)
    monkeypatch.setattr(e, "splits", forbidden)
    monkeypatch.setattr(Path, "read_text", forbidden)
    monkeypatch.setattr(np, "load", forbidden)
    monkeypatch.setattr(np, "savez_compressed", lambda *args, **kwargs: None)
    assert e.fit(records[i], data["val"]) == expected


@pytest.mark.parametrize("i", range(3))
def test_exact_budget_and_replay(setup, i):
    records, data, result = setup
    seed = e.SEEDS[i]
    x, y, d = data["test"]
    run = result["runs"][i]
    require_replay(seed, e.HERE / f"test-{seed}.npz", e.OUT / f"paired-{seed}.npz")
    with (
        np.load(e.HERE / f"test-{seed}.npz") as saved,
        np.load(e.OUT / f"paired-{seed}.npz") as z,
    ):
        for key in ["router_k", "router_pred", "d", "y"]:
            np.testing.assert_array_equal(z[key], saved[key])
        assert np.array_equal(z["y"], y[:, -1]) and np.array_equal(z["d"], d)
        budget = int(saved["router_k"].sum())
        plan, mix = e.exact_plan(run["selection"], x, budget, seed)
        assert plan.sum() == budget == run["rule_updates"] == run["router_updates"]
        assert abs(saved["router_k"].mean() - plan.mean()) <= 0.0001
        assert mix == run["mix"] and np.array_equal(plan, z["rule_k"])
        body, _, _ = e.restore(records[i])
        actual, _ = e.predict(body, x, plan=plan)
        np.testing.assert_array_equal(actual, z["rule_pred"])
        for j, m in enumerate(result["comparison"][i]["metrics"].values()):
            idx = d == j if j else d > 0
            for name in ["router", "rule"]:
                assert (
                    m[name + "_pct"]
                    == 100 * (z[name + "_pred"][idx] == z["y"][idx]).mean()
                )
                assert m[name + "_k"] == pytest.approx(z[name + "_k"][idx].mean())
            assert m["delta_pt"] == pytest.approx(m["router_pct"] - m["rule_pct"])
            assert m["delta_k"] == pytest.approx(m["router_k"] - m["rule_k"])


def test_no_silent_budget_fallback(setup):
    _, data, result = setup
    x = data["test"][0]
    sel = result["runs"][0]["selection"]
    for key, change in [("low", -1), ("high", 1)]:
        table = np.array(sel[key])[e.count_groups(x)]
        assert np.array_equal(e.exact_plan(sel, x, table.sum(), 42)[0], table)
        with pytest.raises(ValueError):
            e.exact_plan(sel, x, table.sum() + change, 42)


def test_shared_bootstrap_draws(setup):
    _, data, _ = setup
    x, _, d = data["test"]
    a, b = e.pair_indices(x, d)
    diff = np.zeros((len(x), 2, 2), dtype=int)
    diff[a, 0] = np.arange(len(a))[:, None] % 2
    diff[b, 0] = -diff[a, 0]
    diff[:, 1] = -diff[:, 0]
    ci = e.paired_bootstrap(x, d, diff)
    assert ci[1, 0, 0, 0] < 50 < ci[1, 0, 0, 1]
    assert not ci[0].any()  # twin rows must cancel
    assert not ci[:, -1].any()  # opposite seeds must cancel


def test_recompute_intervals_and_verdict(setup):
    _, data, result = setup
    raw = []
    for seed in e.SEEDS:
        if not (e.OUT / f"paired-{seed}.npz").is_file():
            pytest.skip("Requires paired firing-control predictions")
        with np.load(e.OUT / f"paired-{seed}.npz") as z:
            methods = [
                np.column_stack([z[name + "_pred"] == z["y"], z[name + "_k"].sum(1)])
                for name in ["router", "rule"]
            ]
            raw.append(np.stack(methods, axis=1))
    assert result["bootstrap"]["resamples"] == e.RESAMPLES == 10_000
    comparison = e.summarize(data["test"], np.stack(raw, axis=1))
    assert comparison == result["comparison"]


def test_published_budgets_and_verdict(setup):
    _, data, result = setup
    comparison = result["comparison"]
    parent = json.loads((e.HERE / "results.json").read_text())["runs"]
    tables = json.loads((e.OUT / "tables.json").read_text())
    x = data["test"][0]
    for run, row, source, table in zip(
        result["runs"], comparison[:-1], parent, tables, strict=True
    ):
        seed = run["seed"]
        assert seed == row["seed"] == source["seed"] == table["seed"]
        assert table == run["selection"]
        router = source["methods"]["router"]["overall"]
        plan, mix = e.exact_plan(table, x, router["updates"], seed)
        assert mix == run["mix"]
        assert (
            plan.sum()
            == router["updates"]
            == run["rule_updates"]
            == run["router_updates"]
        )
        metrics = row["metrics"]["overall"]
        assert metrics["router_pct"] == router["acc"]
        for key in ("router_k", "rule_k"):
            assert metrics[key] == pytest.approx(plan.mean(), abs=1e-14)
        assert metrics["delta_pt"] == pytest.approx(
            metrics["router_pct"] - metrics["rule_pct"]
        )
    for group, mean in comparison[-1]["metrics"].items():
        for field in [
            "router_pct",
            "rule_pct",
            "delta_pt",
            "router_k",
            "rule_k",
            "delta_k",
        ]:
            assert mean[field] == pytest.approx(
                np.mean([r["metrics"][group][field] for r in comparison[:-1]])
            )
    assert result["passed"] == all(
        r["metrics"]["overall"]["delta_pt"] > 0
        and r["metrics"]["overall"]["ci95_pt"][0] > 0
        for r in comparison[:-1]
    )
