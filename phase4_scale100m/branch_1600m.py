"""Single-device section 8 fork and matched-budget evaluation, without checkpoint edits."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

from distill_gate_100m import GROUPS, LIMIT
from train_section import sha

HERE = Path(__file__).resolve().parent
PROBS = {"mix20": "0.2,0.8,0,0", "mix40": "0.4,0.6,0,0"}
BUDGETS = ("1.30", "1.40", "1.50")
CONTEXTS = (128, 512)
SHARD = 200_000_000
SHORT = 50_000_000


def train_args(action, state, data, device):
    sig = state["signature"]
    manifest = data / "manifest.json"
    meta = json.loads(manifest.read_text())
    if (
        sha(manifest) != sig["data"]
        or meta.get("branch_after") != 8
        or meta["shard_tokens"] != SHARD
        or len(meta["shards"]) < 10
        or sig["world"] != 1
        or sig["device"] != device
        or sig["variant"] != "looped"
        or sig["lr_schedule"] != "wsd"
        or sig["decay_start_tokens"] != 8 * SHARD
        or sig["decay_end_tokens"] != 10 * SHARD
        or state["branch"] != "fixed"
    ):
        raise ValueError("Need matching single-device fixed WSD 8/10 fork and manifest")
    updates = round(SHORT / sig["batch_tokens"])
    if not 0 < updates * sig["batch_tokens"] < SHARD:
        raise ValueError("Invalid short-run length")
    prev, cursor = {
        "finish9": ("9", updates * sig["batch_tokens"]),
        "finish10": ("9", SHARD),
    }.get(action, ("8", SHARD))
    if (
        state["section"] != prev
        or state["cursor"] != cursor
        or state["complete"] != (cursor == SHARD)
        or state["metrics"]["tokens"] != (int(prev) - 1) * SHARD + cursor
    ):
        raise ValueError("Wrong predecessor, cursor or token count")
    args = ["--section", "10" if action == "finish10" else "9", "--minutes", "0"]
    for key in (
        "seq",
        "micro",
        "batch_tokens",
        "amp",
        "lr",
        "seed",
        "lr_schedule",
        "warmup_tokens",
        "decay_start_tokens",
        "decay_end_tokens",
    ):
        args.extend(["--" + key.replace("_", "-"), str(sig[key])])
    args.append("--checkpoint" if sig["checkpoint"] else "--no-checkpoint")
    if sig["deterministic"]:
        args.append("--deterministic")
    if device == "cpu":
        args.append("--cpu")
    if action in PROBS:
        args.extend(["--branch", "dynamic", "--k-probs", PROBS[action]])
    else:
        args.extend(["--branch", "fixed"])
    if action in ("fixed", *PROBS):
        args.extend(["--max-updates", str(updates)])
    return args


def summarize(result, timings, reference):
    """Require one budget across all groups and both measured contexts."""
    summary = {}
    for key in BUDGETS:
        groups = {}
        for group in GROUPS:
            g = result["groups"][group]
            row = g["rows"][key]
            p = row["mean_k"] - 1
            lottery = (1 - p) * g["k1_ce"] + p * g["k2_ce"]
            baseline = reference["groups"][group]["k2_ce"]
            loss = row["ce"]
            groups[group] = {
                "mean_k": row["mean_k"],
                "ce": loss,
                "L12": lottery,
                "minus_L12": loss - lottery,
                "minus_position": loss - row["position_ce"],
                "minus_shuffle": loss - row["shuffle_ce"],
                "minus_fixed2": loss - baseline,
                "pass": loss - baseline <= LIMIT
                and loss < min(lottery, row["position_ce"], row["shuffle_ce"]),
            }
        speed = {
            str(r["ctx"]): r["speedup_vs_k2"]
            for r in timings
            if r["policy"] == "gate_" + key
        }
        summary[key] = {
            "groups": groups,
            "speedup_vs_k2": speed,
            "pass": all(g["pass"] for g in groups.values())
            and all(speed.get(str(ctx), 0) >= 1.10 for ctx in CONTEXTS),
        }
    return summary


def score(a, common, tokens):
    reference = None
    if a.reference:
        reference = json.loads((a.reference / "summary.json").read_text())
        if (
            reference["tokens"] != tokens
            or reference["branch"] != "fixed"
            or reference["data_sha256"] != sha(a.data / "manifest.json")
            or reference["device"] != a.device
        ):
            raise ValueError("Need matched fixed control")
    output = {
        "tokens": tokens,
        "checkpoint_sha256": sha(a.checkpoint),
        "data_sha256": sha(a.data / "manifest.json"),
        "device": a.device,
        "branch": a.branch,
        "teachers": {},
        "reference_sha256": reference["checkpoint_sha256"]
        if reference
        else sha(a.checkpoint),
    }
    for teacher in ("entropy", "delta_ce"):
        target = a.out / teacher
        subprocess.run(
            [
                sys.executable,
                HERE / "distill_gate_100m.py",
                *common,
                "--teacher",
                teacher,
                "--out",
                target,
            ],
            check=True,
        )
        result = json.loads((target / "results.json").read_text())
        if result["checkpoint_sha256"] != output["checkpoint_sha256"]:
            raise ValueError("Checkpoint changed during evaluation")
        with (target / "speed.jsonl").open("w") as fp:
            subprocess.run(
                [
                    sys.executable,
                    HERE / "infer_100m.py",
                    *common,
                    "--gate",
                    target / "gate.pt",
                    "--ctx",
                    *map(str, CONTEXTS),
                    "--steps",
                    "128",
                    "--budget",
                    *BUDGETS,
                ],
                check=True,
                stdout=fp,
            )
        timings = list(
            map(json.loads, (target / "speed.jsonl").read_text().splitlines())
        )
        baseline = result
        if reference:
            baseline = json.loads((a.reference / teacher / "results.json").read_text())
            if baseline["checkpoint_sha256"] != output["reference_sha256"]:
                raise ValueError("Inconsistent reference checkpoint")
        output["teachers"][teacher] = summarize(result, timings, baseline)
    (a.out / "summary.json").write_text(json.dumps(output, indent=2, allow_nan=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["fixed", *PROBS, "finish9", "finish10", "score"]
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument(
        "--reference", type=Path, help="Fixed score output at same token count"
    )
    a = parser.parse_args(argv)
    state = torch.load(a.checkpoint, weights_only=True, map_location="cpu", mmap=True)
    a.branch = state["branch"]
    if a.action == "score":
        if a.branch != "fixed" and not a.reference:
            parser.error("Dynamic evaluation needs --reference")
        tokens = state["metrics"]["tokens"]
        del state
        a.out.mkdir(parents=True, exist_ok=False)
        score(
            a,
            ["--data", a.data, "--device", a.device, "--checkpoint", a.checkpoint],
            tokens,
        )
        return
    args = train_args(a.action, state, a.data, a.device)
    del state
    if a.compile:
        args.append("--compile")
    a.out.mkdir(parents=True, exist_ok=False)
    subprocess.run(
        [
            sys.executable,
            HERE / "train_section.py",
            "--data",
            a.data,
            "--resume",
            a.checkpoint,
            "--out",
            a.out,
            *args,
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
