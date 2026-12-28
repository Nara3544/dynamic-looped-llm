"""Fit-free validation selection and a single locked test run for Step B."""

import argparse
import json
from itertools import combinations_with_replacement

import numpy as np
import torch

from router import OUT, A, body, data, digest, make_router, predict, sr

DEPTHS = ["all", "1", "2", "3", "4"]
TAUS = [(p, p, p) for p in (0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9)] + [
    (a, b, c)
    for a in (0.01, 0.1, 0.3, 0.5, 0.6)
    for b, c in ((0.1, 0.95), (0.5, 0.95), (0.65, 0.99), (0.8, 0.99), (0.9, 0.99))
]
METHODS = ["router", "fixed4", "position", "shuffle", "set"]
EXTRAS = [
    "position_low",
    "position_high",
    "set_uniform",
    "set_matched",
    "within_depth",
    "position_mix",
    "position_13",
]


def metrics(pred, k, split):
    _, y, d = split
    out = {}
    for label in DEPTHS:
        rows = np.ones(len(d), dtype=bool) if label == "all" else d == int(label)
        ks = k[rows]
        hits = int((pred[rows] == y[rows, -1]).sum())
        out[label] = {
            "n": len(ks),
            "correct": hits,
            "accuracy_pct": 100 * hits / len(ks),
            "total_k": int(ks.sum()),
            "mean_k": float(ks.mean()),
            "answer_k": float(ks[:, -1].mean()),
            "k_by_token": ks.mean(0).tolist(),
            "k_counts": np.bincount(ks.flatten(), minlength=5)[1:].tolist(),
        }
    return out


def acc(stats, depth="all"):
    return stats[depth]["accuracy_pct"]


def score_val(pred, k, val, ref):
    stats = metrics(pred, k, val)
    return {
        "k": stats["all"]["mean_k"],
        "overall": acc(stats),
        "hard": acc(stats, "4"),
        "worst_loss": max(acc(ref, key) - acc(stats, key) for key in ("all", "4")),
    }


def select(rows):
    # Reserve 0.4 pt for validation-to-test variation. No test-dependent retry.
    return min(
        rows,
        key=lambda row: (
            max(0, row["worst_loss"] - 0.6),
            row["k"],
            -row["hard"],
            -row["overall"],
        ),
    )


def grid():
    # Position-only candidates. Include the triangular propagating schedules and
    # all placements of one extra update. Fixed before scoring on validation.
    for j in range(1, 5):
        for offsets in combinations_with_replacement(range(6, 9), j):
            k = np.ones(sr.T, dtype=int)
            np.add.at(k, list(offsets), 1)
            if max(k) <= 4:
                yield k
    for j in [0, 1, 2, 3, 4, 5, 9]:
        k = np.ones(sr.T, dtype=int)
        k[j] += 1
        yield k
    k = np.ones(sr.T, dtype=int)
    yield k.copy()
    for j in [
        7,
        6,
        7,
        8,
        8,
        8,
        6,
        7,
        6,
        5,
        5,
        5,
        4,
        4,
        4,
        3,
        3,
        3,
        2,
        2,
        2,
        1,
        1,
        1,
        0,
        0,
        0,
        9,
        9,
        9,
    ]:
        k[j] += 1
        if k.sum() > 14:
            yield k.copy()


def constant(n, profile):
    return np.tile(np.array(profile, dtype=np.int32), (n, 1))


def position(n, total, bank, seed):
    base, remainder = divmod(total, n)
    lo, hi = bank[str(base)], bank[str(base + bool(remainder))]
    plan = constant(n, lo)
    order = np.random.default_rng(seed + 1000).permutation(n)
    plan[order[:remainder]] = hi
    assert plan.sum() == total
    return plan, constant(n, lo), constant(n, hi)


def position_mix(n, total, config, seed):
    """Stress test: let an input-independent lottery spend heavily on a subset.
    Select the best expected d=4 score on the validation upper envelope.
    A single intermediate profile spends any remaining integer updates.
    """
    best = {
        int(cost): max(rows, key=lambda r: (r["hard"], r["overall"]))
        for cost, rows in config["profile_grid"].items()
    }
    options = []
    for lo, low in best.items():
        for hi, high in best.items():
            if lo >= hi or not n * lo <= total <= n * hi:
                continue
            count, rest = divmod(total - n * lo, hi - lo)
            value = (
                (n - count - bool(rest)) * low["hard"]
                + count * high["hard"]
                + bool(rest) * best[lo + rest]["hard"]
            )
            options.append((value, lo, hi, count, rest))
    if not options:
        return position(n, total, config["profiles"], seed)[0]
    _, lo, hi, count, rest = max(options)
    plan = constant(n, best[lo]["profile"])
    plan[:count] = best[hi]["profile"]
    if rest:
        plan[count] = best[lo + rest]["profile"]
    return plan[np.random.default_rng(seed + 4000).permutation(n)]


def shuffled(k, seed, d=None):
    rng = np.random.default_rng(seed + 2000)
    if d is None:
        return k[rng.permutation(len(k))]
    out = k.copy()
    for level in range(1, 5):
        idx = np.flatnonzero(d == level)
        out[idx] = k[rng.permutation(idx)]
    return out


def oracle(x):
    last = np.where((x >= sr.SET) & (x < sr.OP), np.arange(sr.T), -1).max(1)
    d = sr.L - last
    assert np.all((1 <= d) & (d <= 4))
    k = constant(len(x), [1] * sr.T)
    k[:, 6] = 1 + (d == 4).astype(int)
    k[:, 7] = np.maximum(1, d - 1)
    return k, np.repeat(np.maximum(1, d - 1)[:, None], sr.T, axis=1).astype(np.int32)


def match_set(k, total, seed):
    plan = k.copy()
    delta = int(total - plan.sum())
    direction = 1 if delta >= 0 else -1
    rng = np.random.default_rng(seed + 3000)
    # Add non-essential iterations away from the critical path first.
    for pos in (0, 1, 2, 3, 4, 5, 8, 9, 6, 7):
        for _ in range(3):
            if not delta:
                return plan
            rows = np.where(plan[:, pos] != (4 if direction == 1 else 1))[0]
            ix = rng.permutation(rows)[: abs(delta)]
            plan[ix, pos] += direction
            delta -= direction * len(ix)
    assert not delta
    return plan


def load(seed, device):
    m = body(seed, device)
    router = make_router(device)
    router.load_state_dict(
        torch.load(OUT / f"router-{seed}.pt", map_location="cpu", weights_only=True)
    )
    return m, router.eval()


def validate(m, router, val, seed):
    x = val[0]
    ref = metrics(*predict(m, x, schedule=constant(len(x), [4] * sr.T)), val)
    table = []
    for tau in TAUS:
        row = score_val(*predict(m, x, router=router, tau=tau), val, ref)
        table.append(dict(tau=tau, **row))
    choice = select(table)
    print(seed, "val", choice, flush=True)
    profiles = {}
    by_cost = {}
    for profile in grid():
        cost = int(profile.sum())
        if cost > 14:
            profiles[str(cost)] = profile.tolist()
            continue
        row = score_val(*predict(m, x, schedule=constant(len(x), profile)), val, ref)
        by_cost.setdefault(str(cost), []).append(dict(profile=profile.tolist(), **row))
    for key, rows in by_cost.items():
        profiles[key] = max(rows, key=lambda r: (r["overall"], r["hard"]))["profile"]
    return {
        "seed": seed,
        "tau": choice["tau"],
        "selection": choice,
        "grid": table,
        "profile_grid": by_cost,
        "profiles": profiles,
        "base_sha256": digest(A / f"VariableLooped-{seed}.pt"),
        "router_sha256": digest(OUT / f"router-{seed}.pt"),
        "params": sum(p.numel() for p in router.parameters()),
    }


def calibrate(seed, val, device):
    m, router = load(seed, device)
    choice = validate(m, router, val, seed)
    (OUT / f"val-{seed}.json").write_text(json.dumps(choice, indent=2) + "\n")


def gates(k, overall, hard, pos, shuffle):
    return {"1": k <= 2, "2": min(overall, hard) >= -1, "3": min(pos, shuffle) >= 2}


def evaluate(seed, test, device, config):
    assert config["seed"] == seed
    assert config["router_sha256"] == digest(OUT / f"router-{seed}.pt")
    assert config["base_sha256"] == digest(A / f"VariableLooped-{seed}.pt")
    m, router = load(seed, device)
    x, y, d = test
    pred, k = predict(m, x, router=router, tau=config["tau"])
    n, total = len(k), int(k.sum())
    b, lo, hi = position(n, total, config["profiles"], seed)
    rule, uniform = oracle(x)
    plans = {
        "fixed4": constant(n, [4] * sr.T),
        "position": b,
        "shuffle": shuffled(k, seed),
        "set": rule,
        "position_mix": position_mix(n, total, config, seed),
        "position_13": constant(n, config["profiles"]["13"]),
        "position_low": lo,
        "position_high": hi,
        "set_uniform": uniform,
        "set_matched": match_set(rule, total, seed),
        "within_depth": shuffled(k, seed, d),
    }
    results = {"router": metrics(pred, k, test)}
    outputs = {"router_k": k, "router_pred": pred, "depth": d, "answer": y[:, -1]}
    for name, schedule in plans.items():
        guesses, ks = predict(m, x, schedule=schedule)
        assert np.array_equal(ks, schedule)
        if name in (
            "position",
            "shuffle",
            "set_matched",
            "within_depth",
            "position_mix",
        ):
            assert ks.sum() == total
        if name == "fixed4":
            with np.load(A / f"VariableLooped-{seed}-test.npz") as ref:
                np.testing.assert_array_equal(guesses, ref["pred"][:, 3])
        results[name] = metrics(guesses, ks, test)
        outputs[name + "_k"] = ks
        outputs[name + "_pred"] = guesses
    np.savez_compressed(OUT / f"test-{seed}.npz", **outputs)
    delta = {
        name: {key: acc(results["router"], key) - acc(stats, key) for key in DEPTHS}
        for name, stats in results.items()
        if name != "router"
    }
    gate = gates(
        float(k.mean()),
        delta["fixed4"]["all"],
        delta["fixed4"]["4"],
        delta["position"]["4"],
        delta["shuffle"]["4"],
    )
    print(seed, gate, results["router"]["all"], delta, flush=True)
    return {
        "seed": seed,
        "val": config,
        "metrics": results,
        "delta_pt": delta,
        "gate": gate,
        "position_mix": {
            "low": lo[0].tolist(),
            "high": hi[0].tolist(),
            "n_high": total % n,
        },
        "agreement_with_set_pct": float(100 * np.all(k == rule, axis=1).mean()),
    }


def aggregate(runs):
    def pair(xs):
        return {"mean": float(np.mean(xs)), "sd": float(np.std(xs, ddof=1))}

    summary = {
        name: {
            key: {
                field: pair([r["metrics"][name][key][field] for r in runs])
                for field in ["mean_k", "answer_k", "accuracy_pct"]
            }
            for key in DEPTHS
        }
        for name in METHODS + EXTRAS
    }
    delta = {
        name: {key: pair([r["delta_pt"][name][key] for r in runs]) for key in DEPTHS}
        for name in METHODS[1:] + EXTRAS
    }
    passed = {g: all(r["gate"][g] for r in runs) for g in ("1", "2", "3")}
    return {
        "runs": runs,
        "summary": summary,
        "delta_pt": delta,
        "gate": passed,
        "passed": all(passed.values()),
        "dataset": json.loads((A / "data.json").read_text()),
        "torch": str(torch.__version__),
        "device": "mps",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["val", "test"])
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=list(sr.SEEDS), choices=sr.SEEDS
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    assert torch.backends.mps.is_available()
    splits = data()
    if args.mode == "val":
        for seed in args.seeds:
            calibrate(seed, splits["val"], "mps")
    else:
        configs = [
            json.loads((OUT / f"val-{seed}.json").read_text()) for seed in sr.SEEDS
        ]
        runs = [evaluate(c["seed"], splits["test"], "mps", c) for c in configs]
        (OUT / "results.json").write_text(json.dumps(aggregate(runs), indent=2) + "\n")
