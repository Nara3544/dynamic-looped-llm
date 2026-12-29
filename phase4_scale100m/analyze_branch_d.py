"""Freeze one training-only choice, then independently verify the saved score tables."""

import argparse
import json
from pathlib import Path

import numpy as np

from ablate_branch_d import ARMS, summarize_ablation
from bench_dynamic_100m import aggregate, verdict
from distill_gate_100m import GROUPS
from dynamic_data_100m import BUDGETS, load_policy, save_policy, write_json
from dynamic_quality_100m import WINDOW_COLUMNS, summarize
from screen_branch_d import BRANCH, branch_meta, load_d
from train_section import sha


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def choose(development, confirmation):
    """Equal window counts on both slices. No access to validation data."""
    scores = {}
    for exit_name in ("short", "long"):
        for gate_name in ("short", "long"):
            key = f"{exit_name}/{gate_name}"
            table = [
                float(row[exit_name][f"{gate_name}/{k}"])
                for row in (development, confirmation)
                for k in BUDGETS
            ]
            if not np.isfinite(table).all():
                raise ValueError("Nonfinite selection score")
            scores[key] = float(np.mean(table))
    return min(scores, key=scores.get), scores


def select(root):
    dev = root / "dev"
    short = dev / "short_policy.pt"
    long = dev / "scale/policy.pt"
    check = read(dev / "confirm/metadata.json")
    if sha(short) != check["policy_sha256"] or sha(long) != check["alternative_sha256"]:
        raise ValueError("Confirmation used different policies")
    scale = read(dev / "scale/results.json")
    if (
        sha(long) != scale["policy_sha256"]
        or sha(short) != read(dev / "scale/metadata.json")["policy_sha256"]
    ):
        raise ValueError("Scale comparison used different policies")
    selection, means = choose(scale["ce"], read(dev / "confirm/results.json")["ce"])
    which_h, which_g = selection.split("/")
    m, _, _ = load_d("cpu")
    arms = {
        k: load_policy(p, m, branch_meta())
        for k, p in (("short", short), ("long", long))
    }
    halt, _, exit_cal, a = arms[which_h]
    _, gate, gate_cal, b = arms[which_g]
    # Gate features are independent of the exit. The position control is
    # calibrated from the endpoint losses of the selected exit only.
    cal = {**gate_cal, "position": exit_cal["position"]}
    fit = {
        k: a[k]
        for k in (
            "exit",
            "use_base",
            "exit_windows",
            "cal_windows",
            "ridge_windows",
            "hard_weight",
            "seed",
            "dtype",
            "device",
            "batch",
            "torch",
        )
        if k in a
    }
    fit.update(
        {
            k: b[k]
            for k in (
                "gate_windows",
                "width",
                "teacher",
                "horizon",
                "raw_teacher",
                "teacher_fit",
            )
        }
    )
    fit.update(
        exit_start=4194304 if which_h == "short" else 33554432,
        gate_start=8388608 if which_g == "short" else 50331648,
    )
    target = root / "policy.pt"
    save_policy(target, branch_meta(), halt, gate, cal, fit)
    load_policy(target, m, branch_meta())
    record = {
        "exit_gate": selection,
        "mean_dev_ce": means,
        "fit": fit,
        "policy_sha256": sha(target),
        "protocol_sha256": sha(root / "protocol.json"),
    }
    write_json(root / "selection.json", record)
    print(selection, means, flush=True)


def verify(root):
    sel = read(root / "selection.json")
    digest = sha(root / "policy.pt")
    if (
        digest != sel["policy_sha256"]
        or sha(root / "protocol.json") != sel["protocol_sha256"]
    ):
        raise ValueError("Selection record differs from policy or protocol")
    protocol = read(root / "protocol.json")["evaluation"]
    q = read(root / "quality/results.json")
    a = read(root / "components/results.json")
    old = read(root / "dev/baseline.json")
    archive = read(BRANCH / "results.json")["rows"]
    if a["policy_sha256"] != digest or a["columns"][1:] != list(ARMS):
        raise ValueError("Wrong ablation source")
    for stage in ("quality", "audit", "speed_cpu", "speed_mps"):
        if read(root / stage / "metadata.json")["policy_sha256"] != digest:
            raise ValueError(f"Wrong policy for {stage}")
    effects = {}
    for domain in GROUPS:
        evaluated = q[domain]
        if evaluated["tokens"] != protocol["group_tokens"][domain] or evaluated[
            "window_columns"
        ] != list(WINDOW_COLUMNS):
            raise ValueError("Unexpected score schema or coverage")
        for name, base in (("k1_ce", "D1"), ("k2_ce", "D2")):
            np.testing.assert_allclose(
                evaluated[name], old[domain][base]["ce"], atol=1e-6, rtol=0
            )
        effects[domain] = {}
        scores = read(root / "quality" / f"{domain}_windows.json")
        ablations = read(root / "components" / f"{domain}_windows.json")
        for k in BUDGETS:
            actual = summarize(scores[k], 2000, 42)
            arms = summarize_ablation(ablations[k])
            if actual != evaluated["rows"][k] or arms != a["groups"][domain][k]:
                raise ValueError("Reported metrics do not match paired window sums")
            np.testing.assert_allclose(
                arms["ce"]["all"], actual["ce"], atol=1e-6, rtol=0
            )
            np.testing.assert_allclose(
                arms["ce"]["old_entropy"],
                old[domain]["D_2_" + k]["ce"],
                atol=1e-6,
                rtol=0,
            )
            effects[domain][k] = {
                **{
                    x: actual[x]
                    for x in (
                        "ce",
                        "mean_k",
                        "minus_L12",
                        "minus_adapted_L12",
                        "minus_fixed2",
                        "minus_position",
                        "minus_shuffle",
                        "exit_effect",
                        "selection_effect",
                        "history_effect",
                        "quality_pass",
                    )
                },
                "minus_old": arms["all_minus_arm"]["old_entropy"],
                "minus_archived_A2": actual["ce"] - archive["A2"][domain]["ce"],
                "paired_control_intervals_negative": actual[
                    "paired_controls_ci95_below_zero"
                ],
            }
    audits = read(root / "audit/results.json")
    checks = [
        t
        for domain in audits["cache"].values()
        for r in domain.values()
        for t in r["checks"]
    ]
    max_ce = max(v["absolute_ce_error"] for v in checks)
    if len(checks) != 27 or max_ce > 1e-5:
        raise ValueError("Incomplete or inaccurate cache replay")
    decisions = {}
    for backend in ("cpu", "mps"):
        speed = read(root / f"speed_{backend}/results.json")
        for result in speed.values():
            if aggregate(result["runs"], 42) != result["policies"]:
                raise ValueError("Unreproducible timing ratio")
        decisions[backend] = verdict(q, speed, False)
    summary = {
        "policy_sha256": digest,
        "metrics": effects,
        "checks": len(checks),
        "max_ce_error": max_ce,
        "greedy_changes": sum(v["greedy_changes"] for v in checks),
        "verdict": decisions,
    }
    write_json(root / "verified.json", summary)
    print("verified", digest, max_ce, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "verify"))
    parser.add_argument("--root", type=Path, default=Path("dynamic_results_26m"))
    args = parser.parse_args()
    (select if args.stage == "select" else verify)(args.root)
