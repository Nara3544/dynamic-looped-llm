"""Compute metrics from saved predictions. Values are fractions unless noted."""

import hashlib
import itertools
import json

import numpy as np
import torch

from evaluate import labels
from problems import VOCAB, audit, matched, split
from shuffle import analyze, summary
from train import BATCH, COMMON, HERE, MODELS, SEEDS, STEPS

NAMES = ("Dense", "FixedLooped", "DynamicB4", "K1", "K2", "K3", "K4", "ignore_if0")


def experiment_one(outputs):
    scores = {}
    for k in range(2, 7):
        y, simple, fires = labels(split(k))
        sensitive = y != simple
        dynamic = outputs["DynamicB4"][f"k{k}"]
        assert dynamic.shape == (len(SEEDS), len(y), 5 + k + 2)
        preds = {n: outputs[n][f"k{k}"][:, :, 0] for n in MODELS}
        preds.update({f"K{i}": dynamic[:, :, i] for i in range(1, 5)})
        preds["ignore_if0"] = np.broadcast_to(simple, (len(SEEDS), len(y)))
        counts = dynamic[:, :, 5:]
        assert np.all((counts >= 1) & (counts <= 4))
        models = {}
        for name in NAMES:
            ok = preds[name] == y
            models[name] = {
                "all": summary(ok.mean(1)),
                "sensitive": summary(ok[:, sensitive].mean(1)),
                "other": summary(ok[:, ~sensitive].mean(1)),
                "correct": ok.sum(1).tolist(),
                "correct_sensitive": ok[:, sensitive].sum(1).tolist(),
            }
        scores[str(k)] = {
            "split": "val" if k <= 4 else "ood",
            "n": len(y),
            "n_sensitive": int(sensitive.sum()),
            "fires": np.bincount(fires).tolist(),
            "models": models,
            "K": summary(counts.mean((1, 2))),
            "Kq": summary(counts[:, :, -1].mean(1)),
        }
    return scores


def read_outputs():
    outputs, meta = {}, {}
    for name in MODELS:
        meta[name] = [
            json.loads((HERE / f"{name}-{seed}.json").read_text()) for seed in SEEDS
        ]
        arrays = []
        for seed in SEEDS:
            with np.load(HERE / f"{name}-{seed}.npz") as f:
                arrays.append(dict(f))
        outputs[name] = {k: np.stack([a[k] for a in arrays]) for k in arrays[0]}
    assert {m["params"] for rows in meta.values() for m in rows} == {149569}
    for i, seed in enumerate(SEEDS):
        assert {meta[n][i]["seed"] for n in MODELS} == {seed}
        assert len({meta[n][i]["batch_sha256"] for n in MODELS}) == 1
        assert all(str(STEPS) in meta[n][i]["losses"] for n in MODELS)
    return outputs, meta


def main():
    outputs, meta = read_outputs()
    y, simple, fires = labels(list(itertools.chain.from_iterable(matched())))
    dyn = outputs["DynamicB4"]
    result = {
        "config": {
            "seeds": SEEDS,
            "steps": STEPS,
            "batch": BATCH,
            "vocab": VOCAB,
            "common": COMMON,
            "ff_widths": {"static": [128, 129, 129, 128], "dynamic": [128] * 4},
            "loops": {"Dense": 1, "FixedLooped": 2, "DynamicB4": "1..4"},
            "tau": 0.5,
            "lr": [[1, 0.002], [3201, 0.0005]],
            "optimizer": "AdamW",
            "device": "Apple M5 MPS",
            "numpy": np.__version__,
            "torch": torch.__version__,
            "sd": "sample across three seeds",
            "accuracy": "fraction",
        },
        "checksums": {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(HERE.iterdir())
            if f.suffix in {".npz", ".pt"}
        },
        "training": meta,
        "split": audit(),
        "experiment1": experiment_one(outputs),
        "matched_simple": float((simple == y).mean()),
        "experiment2": {
            name: analyze(dyn["schedules"], dyn["grid"], y, fires, same)
            for name, same in [("within_bag", False), ("within_order", True)]
        },
    }
    (HERE / "results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
