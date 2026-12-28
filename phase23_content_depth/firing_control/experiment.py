"""Validation-only firing-table search and a label-blind, exact-budget replay."""

import itertools
import json
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from phase23_content_depth.evaluate import (
    count_groups,
    count_rule,
    pair_indices,
    predict,
    restore,
)
from phase23_content_depth.tasks import HERE, SEEDS, T, audit, splits

OUT = Path(__file__).resolve().parent

# These groups occur at most once per program, so randomizing a single entry
# gives linear interpolation of validation scores, even with token interactions.
SINGLE = (0, 4, 6, 8, 10, 12, 13, 14, 15)
RESAMPLES = 10_000
BOOT_SEED = 20261231


def candidates(mode, groups):
    """All tables changing up to two observed group entries from the mode."""
    tables = []
    for size in range(3):
        for ids in itertools.combinations(np.unique(groups), size):
            options = [sorted({1, 2, 3, 4} - {mode[i]}) for i in ids]
            for values in itertools.product(*options):
                tab = mode.copy()
                tab[list(ids)] = values
                tables.append(tab)
    return np.array(tables)


def edges(tables, groups, target):
    """Feasible adjacent pairs at the validation router's total updates."""
    costs = tables @ np.bincount(groups.ravel(), minlength=tables.shape[1])
    index = {tuple(tab): i for i, tab in enumerate(tables)}
    pairs = []
    for i in np.flatnonzero(costs <= target):
        for key in SINGLE:
            other = tables[i].copy()
            other[key] += 1
            j = index.get(tuple(other))
            if j is not None and costs[j] >= target and costs[j] > costs[i]:
                pairs.append((int(i), j, key))
    return costs, pairs


def score_tables(body, x, answers, groups, tables, ids):
    """Deduplicate equal plans for each guard pattern, evaluating all val rows."""
    scores = np.zeros(len(tables), dtype=np.int64)
    subset = tables[ids]
    for pattern in np.unique(groups, axis=0):
        rows = np.flatnonzero((groups == pattern).all(1))
        plans, inv = np.unique(subset[:, pattern], axis=0, return_inverse=True)
        tokens = np.tile(x[rows], (len(plans), 1))
        pred, _ = predict(body, tokens, plan=np.repeat(plans, len(rows), axis=0))
        correct = (pred.reshape(len(plans), -1) == answers[rows]).sum(1)
        scores[ids] += correct[inv.reshape(-1)]
    return scores


def choose(tables, costs, pairs, correct, agreement, target):
    """Expected val correct, then val K matches, then earliest enumerated pair."""

    def rank(pair):
        i, j, _ = pair
        p = Fraction(int(target - costs[i]), int(costs[j] - costs[i]))
        return tuple(int(a[i]) + p * int(a[j] - a[i]) for a in (correct, agreement))

    winner = max(pairs, key=rank)
    i, j, key = winner
    hits, matches = rank(winner)
    return {
        "low": tables[i].tolist(),
        "high": tables[j].tolist(),
        "group": key,
        "low_id": i,
        "high_id": j,
        "val_budget": int(target),
        "val_costs": [int(costs[i]), int(costs[j])],
        "val_correct": [int(correct[i]), int(correct[j])],
        "val_expected_correct": float(hits),
        "val_expected_matches": float(matches),
        "n_candidates": len(tables),
        "n_pairs": len(pairs),
    }


def fit(record, val):
    seed = record["seed"]
    body, gate, tau = restore(record)
    x, y, _ = val
    pred, k = predict(body, x, gate, tau)
    assert abs(100 * (pred == y[:, -1]).mean() - record["best"]["acc"]) < 1e-6
    assert abs(k.mean() - record["best"]["k"]) < 1e-6
    groups = count_groups(x)
    mode = count_rule(x, k)
    tables = candidates(mode, groups)
    costs, pairs = edges(tables, groups, k.sum())
    ids = np.unique(np.array(pairs)[:, :2])
    correct = score_tables(body, x, y[:, -1], groups, tables, ids)
    hist = np.zeros((16, 5), dtype=np.int64)
    np.add.at(hist, (groups, k), 1)
    agreement = hist[np.arange(16), tables].sum(1)
    selected = choose(tables, costs, pairs, correct, agreement, k.sum())
    np.savez_compressed(
        OUT / f"val-{seed}.npz",
        tables=tables,
        costs=costs,
        pairs=pairs,
        scored=ids,
        correct=correct,
        agreement=agreement,
    )
    return dict(seed=seed, mode=mode.tolist(), n_scored=len(ids), **selected)


def exact_plan(selection, x, budget, seed):
    """Use only group membership and one scalar total. No per-row gate signal."""
    groups = count_groups(x)
    low, high = np.array(selection["low"]), np.array(selection["high"])
    key = selection["group"]
    assert key in SINGLE and np.array_equal(high - low, np.arange(len(low)) == key)
    plan = low[groups]
    eligible = np.flatnonzero(groups == key)
    assert np.max((groups == key).sum(1)) <= 1
    take = int(budget - plan.sum())
    if not 0 <= take <= len(eligible):
        raise ValueError("Sealed validation pair cannot bracket this test budget")
    chosen = np.random.default_rng(seed + 3000).permutation(eligible)[:take]
    plan.flat[chosen] += 1
    assert plan.sum() == budget and plan.min() >= 1 and plan.max() <= 4
    return plan, {
        "eligible": len(eligible),
        "high_count": take,
        "rng_seed": seed + 3000,
    }


def setup():
    torch.set_num_threads(2)
    data = splits()
    assert audit(data) == json.loads((HERE / "data.json").read_text())
    records = json.loads((HERE / "selection.json").read_text())
    assert tuple(r["seed"] for r in records) == SEEDS
    return records, data


def seal(records, val):
    choices = []
    for record in records:
        result = fit(record, val)
        print(result, flush=True)
        choices.append(result)
    (OUT / "tables.json").write_text(json.dumps(choices, indent=2) + "\n")


def replay(record, selection, test):
    seed = record["seed"]
    assert selection["seed"] == seed
    x, y, d = test
    body, gate, tau = restore(record)
    pred, k = predict(body, x, gate, tau)
    plan, mix = exact_plan(selection, x, k.sum(), seed)
    other, used = predict(body, x, plan=plan)
    assert np.array_equal(plan, used)
    with np.load(HERE / f"test-{seed}.npz") as orig:
        for field, actual in {
            "x": x,
            "y": y[:, -1],
            "d": d,
            "router_k": k,
            "router_pred": pred,
        }.items():
            np.testing.assert_array_equal(actual, orig[field])
    np.savez_compressed(
        OUT / f"paired-{seed}.npz",
        router_pred=pred,
        router_k=k,
        rule_pred=other,
        rule_k=plan,
        y=y[:, -1],
        d=d,
    )
    correct = np.stack((pred, other), axis=1) == y[:, -1, None]
    totals = np.stack((k, plan), axis=1).sum(2)
    metadata = {
        "seed": seed,
        "selection": selection,
        "mix": mix,
        "mode_agreement_pct": float(
            100 * (np.array(selection["mode"])[count_groups(x)] == k).mean()
        ),
        "agreement_pct": float(100 * (plan == k).mean()),
        "router_updates": int(k.sum()),
        "rule_updates": int(plan.sum()),
    }
    return metadata, np.stack((correct, totals), axis=-1)


def paired_bootstrap(x, d, delta):
    """Row differences [question, seed, metric]. Resample mode twins together.

    Drawing frequencies of distinct joint difference vectors is equivalent to
    drawing individual rows with replacement. All seeds share each draw.
    """
    rng = np.random.default_rng(BOOT_SEED)
    a, b = pair_indices(x, d)
    n = len(a)
    assert np.array_equal(np.bincount(d)[1:], [n] * 4)
    assert len(np.unique(b)) == n
    sums = np.empty((RESAMPLES, 4, *delta.shape[1:]), dtype=np.int64)
    for depths, indices in [
        ([0, 2], [a, b]),
        ([1], [np.flatnonzero(d == 2)]),
        ([3], [np.flatnonzero(d == 4)]),
    ]:
        block = np.stack([delta[idx] for idx in indices], axis=1)
        vectors, freq = np.unique(block.reshape(n, -1), axis=0, return_counts=True)
        weights = rng.multinomial(n, freq / n, size=RESAMPLES)
        sums[:, depths] = (weights @ vectors).reshape(RESAMPLES, *block.shape[1:])
    draws = sums / n
    draws = np.concatenate((draws.mean(axis=1, keepdims=True), draws), axis=1)
    draws = np.concatenate((draws, draws.mean(axis=2, keepdims=True)), axis=2)
    return np.quantile(draws * [100, 1 / T], [0.025, 0.975], axis=0).transpose(
        1, 2, 3, 0
    )


def summarize(test, raw):
    # axes: question, seed, method (router/rule), metric (hit/updates)
    x, _, d = test
    ci = paired_bootstrap(x, d, raw[:, :, 0] - raw[:, :, 1])
    rows = []
    for i, seed in enumerate([*SEEDS, "mean"]):
        values = raw[:, i] if i < len(SEEDS) else raw.sum(axis=1)
        scale = np.array([100, 1 / T]) / (1 if i < len(SEEDS) else len(SEEDS))
        metrics = {}
        for j, label in enumerate(["overall", "d1", "d2", "d3", "d4"]):
            subset = values[d == j] if j else values
            avg = subset.mean(axis=0) * scale
            diff = (subset[:, 0] - subset[:, 1]).mean(axis=0) * scale
            metrics[label] = {
                "n": len(subset),
                "router_pct": float(avg[0, 0]),
                "rule_pct": float(avg[1, 0]),
                "delta_pt": float(diff[0]),
                "ci95_pt": ci[j, i, 0].tolist(),
                "router_k": float(avg[0, 1]),
                "rule_k": float(avg[1, 1]),
                "delta_k": float(diff[1]),
                "ci95_k": ci[j, i, 1].tolist(),
            }
        overall = metrics["overall"]
        rows.append(
            {
                "seed": seed,
                "metrics": metrics,
                "win": overall["delta_pt"] > 0,
                "passed": overall["delta_pt"] > 0 and overall["ci95_pt"][0] > 0,
            }
        )
    return rows


def evaluate(records, test):
    choices = json.loads((OUT / "tables.json").read_text())
    metadata, raw = zip(
        *(replay(r, sel, test) for r, sel in zip(records, choices, strict=True))
    )
    rows = summarize(test, np.stack(raw, axis=1))
    result = {
        "hardware": subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        "device": "mps",
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "data": json.loads((HERE / "data.json").read_text())["splits"],
        "checkpoints": records,
        "runs": metadata,
        "bootstrap": {
            "resamples": RESAMPLES,
            "seed": BOOT_SEED,
            "method": "paired stratified percentile, joint d1/d3 mode pairs, common indices across fixed seeds",
        },
        "sign": "router minus rule",
        "comparison": rows,
        "passed": all(row["passed"] for row in rows[:-1]),
    }
    (OUT / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    return result


if __name__ == "__main__":
    records, data = setup()
    seal(records, data["val"])
    result = evaluate(records, data["test"])
    print("PASS" if result["passed"] else "FAIL")
