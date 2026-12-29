"""Fixed post-selection ablations on the three Branch D validation streams.

All decisions are causal. Nothing here updates the frozen policy, thresholds,
or budget. Reuse exactly the votes and shared states when comparing final KV.
"""

import argparse
from pathlib import Path

import torch

from distill_gate_100m import GROUPS
from dynamic_components_100m import arm_names, compare_components
from dynamic_components_100m import summarize_ablation as _summarize
from dynamic_data_100m import load_policy, write_json
from screen_branch_d import D_DATA, branch_meta, d_splits, load_d, v10_slots
from train_section import sha

ARMS = arm_names("kl", True)


def summarize_ablation(rows, seed=42, draws=2000):
    return _summarize(rows, ARMS, seed, draws)


def study(model, stream, halt, gate, cal, old):
    return compare_components(
        model,
        stream,
        halt,
        gate,
        cal,
        512,
        4,
        legacy=(model.gate_scores, old),
        slot_fn=v10_slots,
        teacher="kl",
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    p.add_argument("--data", type=Path, default=D_DATA)
    p.add_argument("--policy", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if a.out.exists():
        p.error("Use a new output directory")
    torch.set_num_threads(2)
    digest = sha(a.policy)
    model, streams, old = load_d(a.device, a.data)
    parts = d_splits(streams)
    h, g, cal, _ = load_policy(a.policy, model, branch_meta())
    a.out.mkdir(parents=True, exist_ok=False)
    result = {"policy_sha256": digest, "columns": ["tokens", *ARMS], "groups": {}}
    for group in GROUPS:
        summary, windows = study(model, parts[group], h, g, cal, old)
        write_json(a.out / f"{group}_windows.json", windows)
        result["groups"][group] = summary
        print(group, summary["1.40"]["ce"], flush=True)
    if sha(a.policy) != digest:
        raise RuntimeError("Policy changed during scoring")
    write_json(a.out / "results.json", result)


if __name__ == "__main__":
    main()
