"""Forced-K evaluation, paired by input and seed. All rates are percentages."""

import argparse
import hashlib
import json

import numpy as np
import torch

from state_reset import HERE, SEEDS, L, audit, restore, splits


def gate(counts, n):
    """Row d, column K. n is the common denominator per cell, summed over seeds."""
    c = np.asarray(counts, dtype=np.int64)
    if c.shape != (4, 4) or n <= 0 or np.any((c < 0) | (c > n)):
        raise ValueError("Expected valid 4 by 4 counts and positive denominator")
    easy = int(c[0, 0])
    easy_delta = int(c[0, 3]) - easy
    hard_delta = int(c[3, 3] - c[3, 0])
    pass1 = 100 * easy >= 90 * n and 100 * abs(easy_delta) <= 2 * n
    pass2 = 100 * hard_delta >= 15 * n
    return {
        "easy_k1_pct": 100 * easy / n,
        "easy_delta_pt": 100 * easy_delta / n,
        "hard_delta_pt": 100 * hard_delta / n,
        "condition1": pass1,
        "condition2": pass2,
        "passed": pass1 and pass2,
    }


def summary(counts, n):
    counts = np.asarray(counts)
    rates = counts * 100.0 / n
    result = {
        "mean_pct": rates.mean(axis=0).tolist(),
        "sample_sd_pct": rates.std(axis=0, ddof=1).tolist(),
        "gate": gate(counts.sum(axis=0), len(counts) * n),
    }
    delta = rates[:, :, 3] - rates[:, :, 0]
    result["k4_minus_k1_pt"] = {
        "mean": delta.mean(axis=0).tolist(),
        "sample_sd": delta.std(axis=0, ddof=1).tolist(),
    }
    return result


def novel_suffix(data, split):
    xt, _, dt = data["train"]
    x, _, d = data[split]
    mask = np.zeros(len(x), dtype=bool)
    for i in range(1, 5):
        train = set(map(tuple, xt[dt == i, L - i : -1].tolist()))
        mask[d == i] = [
            tuple(row) not in train for row in x[d == i, L - i : -1].tolist()
        ]
    return mask


@torch.inference_mode()
def evaluate(path, data, device="mps"):
    model = restore(path, device)
    meta = json.loads(path.with_suffix(".json").read_text())
    meta["checkpoint_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert sum(p.numel() for p in model.parameters()) == meta["params"]
    ks = [1] if model.dense else [1, 2, 3, 4]
    for split in ("val", "test"):
        x, y, d = data[split]
        chunks = torch.from_numpy(x).to(device).split(256)
        pred = np.column_stack(
            [
                torch.cat([model(batch, k)[:, -1].argmax(-1) for batch in chunks])
                .cpu()
                .numpy()
                for k in ks
            ]
        )
        correct = pred == y[:, -1, None]
        n = len(d) // 4
        assert np.all(np.bincount(d)[1:] == n)
        counts = np.stack([correct[d == depth].sum(0) for depth in range(1, 5)])
        novel = novel_suffix(data, split) & (d == 4)
        output = path.with_name(f"{path.stem}-{split}.npz")
        np.savez_compressed(output, pred=pred, answer=y[:, -1], d=d)
        meta[split] = {
            "ks": ks,
            "n_per_depth": n,
            "correct": counts.tolist(),
            "accuracy_pct": (100 * counts / n).tolist(),
            "d4_unseen_suffix_n": int(novel.sum()),
            "d4_unseen_suffix_correct": correct[novel].sum(0).tolist(),
            "predictions": str(output.relative_to(HERE)),
        }
        if not model.dense:
            meta[split]["gate"] = gate(counts, n)
    print(path.name, meta["test"]["accuracy_pct"], flush=True)
    return meta


def evaluate_run(folder, data):
    assert audit(data) == json.loads((folder / "data.json").read_text())
    runs = [evaluate(folder / f"VariableLooped-{seed}.pt", data) for seed in SEEDS]
    dense = evaluate(folder / "Dense-42.pt", data)
    assert all(
        m["params"] == dense["params"] and m["steps"] == dense["steps"] for m in runs
    )
    result = {"VariableLooped": runs, "Dense": dense}
    for split in ("val", "test"):
        result[split] = summary(
            [m[split]["correct"] for m in runs], len(data[split][0]) // 4
        )
    print(result["test"]["gate"])
    (folder / "metrics.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", choices=["A", "A2"], default="A")
    args = parser.parse_args()
    torch.set_num_threads(2)
    evaluate_run(HERE / args.run, splits())
