"""Evaluate sealed choices and rerun the body for each counterfactual plan."""

import itertools
import json
import subprocess

import numpy as np
import torch

from phase23_content_depth.controls import (
    apply_plan,
    fixed_plan,
    frontier,
    shuffled_plan,
)
from phase23_content_depth.model import load, prior
from phase23_content_depth.tasks import (
    FIRST,
    HERE,
    OPS,
    SEEDS,
    N,
    T,
    audit,
    execute,
    splits,
)
from phase23_content_depth.train import forced

MATCHED = ("position", "position_hard", "shuffle")


def restore(record, device="mps"):
    seed = record["seed"]
    path = HERE / f"body-{seed}.pt"
    gate = HERE / f"selected-{seed}.pt"
    assert prior.digest(path) == record["body_sha256"]
    assert prior.digest(gate) == record["gate_sha256"]
    return (
        load(path, device=device),
        load(gate, prior.Gate, device),
        record["best"]["tau"],
    )


@torch.inference_mode()
def predict(model, x, gate=None, tau=0.0, plan=None):
    assert (plan is None) != (gate is None)
    scores, counts = [], []
    for start in range(0, len(x), 1024):
        sl = slice(start, start + 1024)
        a = torch.from_numpy(x[sl]).to("mps")
        if plan is None:
            z, k = prior.rollout(model, a, gate, tau)
        else:
            k = torch.from_numpy(plan[sl]).to("mps")
            z = apply_plan(model, a, k)[:, -1]
        scores.append(z.argmax(1))
        counts.append(k)
    return torch.cat(scores).cpu().numpy(), torch.cat(counts).cpu().numpy().astype(
        np.int64
    )


def summary(correct, k, d, sensitive):
    def measure(mask):
        return {
            "n": int(mask.sum()),
            "correct": int(correct[mask].sum()),
            "updates": int(k[mask].sum()),
            "acc": float(100 * correct[mask].mean()),
            "k": float(k[mask].mean()),
        }

    return {
        "overall": measure(d > 0),
        "depth": [measure(d == j) for j in range(1, 5)],
        "sensitive": measure(sensitive),
        "profile": k.mean(0).tolist(),
    }


def checks(a, methods):
    r = methods["router"]
    ks = [m["k"] for m in r["depth"]]
    gains = {
        name: r["depth"][3]["acc"] - methods[name]["depth"][3]["acc"]
        for name in MATCHED
    }
    delta = r["overall"]["acc"] - methods["fixed4"]["overall"]["acc"]
    passes = {
        "step_a": a[1][0] >= 95 and a[4][3] - a[1][3] >= 20,
        "monotone": all(j > i for i, j in itertools.pairwise(ks)),
        "budget": r["overall"]["k"] <= 2.2,
        "accuracy": delta >= -1.0,
        "hard_margin": min(gains.values()) >= 5.0,
    }
    return {
        "vs_fixed4": delta,
        "hard_gain": gains,
        "criteria": passes,
        "passed": all(passes.values()),
    }


def pair_indices(x, d):
    index = {row.tobytes(): i for i, row in enumerate(x)}
    a = np.flatnonzero(d == 1)
    other = x[a].copy()
    other[:, 0] ^= N
    b = np.array([index[row.tobytes()] for row in other])
    assert np.all(d[b] == 3)
    return a, b


def count_groups(x):
    """A simple causal content heuristic, independent of values and absolute position."""
    fire = (x[:, 1:-1] - FIRST) // OPS == x[:, :1] // N
    groups = np.zeros_like(x)
    groups[:, 1:-1] = 1 + 2 * fire.cumsum(1) + fire
    groups[:, -1] = 11 + fire.sum(1)
    return groups


def count_rule(x, k):
    group = count_groups(x)
    return np.array(
        [np.bincount(k[group == j], minlength=5)[1:].argmax() + 1 for j in range(16)]
    )


def run(record, data):
    seed = record["seed"]
    model, gate, tau = restore(record)
    with np.load(HERE / f"grid-{seed}.npz") as z:
        assert z["body"].item() == record["body_sha256"]
        scores = z["scores"]
        assert scores.shape == (4**T, 4)
    val = data["val"]
    # Establish both frontiers and the content heuristic before test.
    fronts = {key: frontier(scores, key) for key in ("overall", "hard")}
    rule = count_rule(val[0], predict(model, val[0], gate, tau)[1])
    x, y, d = data["test"]
    a = forced(model, data["test"])
    pred, k = predict(model, x, gate, tau)
    plans = {
        "fixed4": np.full_like(x, 4),
        "position": fixed_plan(fronts["overall"], len(x), k.sum(), seed),
        "position_hard": fixed_plan(fronts["hard"], len(x), k.sum(), seed),
        "shuffle": shuffled_plan(k, seed),
        "count": rule[count_groups(x)],
    }
    sensitive = execute(x, ignore_guard=True)[0][:, -1] != y[:, -1]
    methods = {"router": summary(pred == y[:, -1], k, d, sensitive)}
    raw = {"x": x, "d": d, "y": y[:, -1], "router_pred": pred, "router_k": k}
    for name, plan in plans.items():
        if name in MATCHED:
            assert plan.sum() == k.sum()
        other, used = predict(model, x, plan=plan)
        assert np.array_equal(used, plan)
        raw[name + "_pred"] = other
        raw[name + "_k"] = used
        methods[name] = summary(other == y[:, -1], used, d, sensitive)
        if name.startswith("position"):
            u, c = np.unique(plan, axis=0, return_counts=True)
            methods[name]["mixture"] = [
                {"profile": p.tolist(), "rows": int(n)} for p, n in zip(u, c)
            ]
    assert a[4] == [item["acc"] for item in methods["fixed4"]["depth"]]
    i, j = pair_indices(x, d)
    diff = (k[j] - k[i]).sum(1)
    np.savez_compressed(HERE / f"test-{seed}.npz", **raw)
    return dict(
        seed=seed,
        forced=a,
        methods=methods,
        **checks(a, methods),
        count_rule=rule.tolist(),
        count_agreement=float(100 * (plans["count"] == k).mean()),
        mode_pairs={
            "n": len(i),
            "increase": int((diff > 0).sum()),
            "same": int((diff == 0).sum()),
            "decrease": int((diff < 0).sum()),
            "delta_k": float(diff.mean() / T),
        },
        guard_ignored_acc=float(100 * (~sensitive).mean()),
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    data = splits()
    info = audit(data)
    assert info == json.loads((HERE / "data.json").read_text())
    records = json.loads((HERE / "selection.json").read_text())
    assert tuple(r["seed"] for r in records) == SEEDS
    rows = []
    for record in records:
        row = run(record, data)
        print(
            row["seed"], row["criteria"], row["hard_gain"], row["vs_fixed4"], flush=True
        )
        for name, m in row["methods"].items():
            print(
                name,
                [
                    (round(t["acc"], 3), round(t["k"], 4))
                    for t in [m["overall"], *m["depth"]]
                ],
                flush=True,
            )
        rows.append(row)
    out = {
        "data": info,
        "device": "mps",
        "torch": str(torch.__version__),
        "hardware": subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        "selection": records,
        "position_alias": "SET distance",
        "runs": rows,
        "passed": all(r["passed"] for r in rows),
    }
    (HERE / "results.json").write_text(json.dumps(out, indent=2))
