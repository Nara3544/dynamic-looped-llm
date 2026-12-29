"""Teacher-forced two-exit interventions and window lotteries (report §§1, 7)."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from distill_gate_100m import GROUPS, ce, examples
from infer_100m import inference_model, load_model, quota
from train_section import sha


def load_experiment(checkpoint, data, group, device, gate, budget, threshold):
    """Read-only, use the same checkpoint, split, gate and precision as inference."""
    if not 1 <= budget <= 2:
        raise ValueError("Expected 1 <= budget <= 2")
    model, sig = load_model(checkpoint, device)
    digest = sha(checkpoint)
    if gate is not None:
        state = torch.load(gate, map_location="cpu", weights_only=True)
        if state["checkpoint_sha256"] != digest:
            raise ValueError("Gate belongs to another checkpoint")
        model.gate.load_state_dict(state["gate"])
        if threshold is None:
            key = f"{budget:.2f}"
            if float(key) != budget or key not in state["thresholds"]:
                raise ValueError("No calibrated threshold for budget")
            threshold = state["thresholds"][key]
    if threshold is None:
        raise ValueError("Supply --gate or explicit --threshold for checkpoint gate")
    manifest = data / "manifest.json"
    if sha(manifest) != sig["data"]:
        raise ValueError("Incompatible manifest")
    info = json.loads(manifest.read_text(encoding="utf-8"))["validation"][group]
    source = data / f"val_{group}.bin"
    if source.stat().st_size != 2 * info["tokens"] or sha(source) != info["sha256"]:
        raise ValueError("Corrupt validation split")
    stream = np.memmap(source, mode="r", dtype="<u2")
    meta = {
        "checkpoint_sha256": digest,
        "data_sha256": sig["data"],
        "group": group,
        "gate_sha256": sha(gate) if gate else None,
        "budget": budget,
        "threshold": threshold,
        "seq": sig["seq"],
    }
    return inference_model(model), stream, meta


def experiment_args(parser):
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--group", choices=GROUPS, default="general")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--gate", type=Path)
    parser.add_argument("--budget", type=float, default=1.6)
    parser.add_argument("--threshold", type=float)


def window_lotteries(fixed, counts, gate_ce):
    """Token-weighted CE. fixed[k-1] is full-window K=k, never a mixed history."""
    n = sum(counts)
    if not n or len(counts) != len(fixed) or len(fixed) < 2 or min(counts) < 0:
        raise ValueError("Need matching nonnegative depth counts and fixed CEs")
    p = sum(i * count for i, count in enumerate(counts)) / n
    if p > 1:
        raise ValueError("L12 requires mean K <= 2")
    l12 = (1 - p) * fixed[0] + p * fixed[1]
    hist = sum(count / n * loss for count, loss in zip(counts, fixed))
    return {
        "tokens": n,
        "counts": counts,
        "mean_k": 1 + p,
        "fixed": fixed,
        "gate_ce": gate_ce,
        "L12": l12,
        "L_hist": hist,
        "gate_minus_L12": gate_ce - l12,
        "gate_minus_hist": gate_ce - hist,
    }


def _shared(model, first, active):
    # Same recurrence as routed_head. Its output is the *input* to the last block.
    base, h, rope = first
    keep = active.unsqueeze(-1)
    deep = model.inject(torch.cat((h, base), -1)) + model.depth[1]
    for block in model.blocks[1:5]:
        deep = block(torch.where(keep, deep, h), rope)
    return torch.where(keep, deep, h)


@torch.inference_mode()
def replay(model, first, targets, active, t):
    """Four counterfactual tails at fixed past and suffix. Full causal replay, B=1."""
    if (
        targets.shape != active.shape
        or active.size(0) != 1
        or not 0 <= t < active.size(1)
    ):
        raise ValueError("Expected one window and an in-range position")
    # S controls *all* downstream shared-layer states. C replaces just input t
    # of the last block, sufficient because no later block reads its outputs.
    branches = []
    for s in (0, 1):
        mask = active.clone()
        mask[:, t] = bool(s)
        branches.append(_shared(model, first, mask))
    direct, tails = [], {}
    for s, branch in enumerate(branches):
        for c in (0, 1):
            mixed = branch.clone()
            mixed[:, t] = branches[c][:, t]
            losses = ce(model.head(mixed, first[2]), targets)[0]
            tails[f"{s}{c}"] = losses[t + 1 :].double().sum().item()
            if s == c:
                direct.append(losses[t].item())
    a, b, c, d = (tails[k] for k in ("00", "01", "10", "11"))
    return {
        "D": direct[0] - direct[1],
        "F": tails,
        "phi_S": (a - c + b - d) / 2,
        "phi_C": (a - b + c - d) / 2,
        "interaction": a - b - c + d,
    }


def intervention(model, first, targets, scores, threshold, active, t):
    """Reapply the original budget to the suffix only at feasible interior points."""
    n = active.size(1) - t
    b = int(active[0, t:].sum())
    result = {
        "t": t,
        "remaining": b,
        "deep": bool(active[0, t]),
        "exchange": None,
        "Omega": None,
        "Y": None,
    }
    if b in (0, n):
        # Both actions cannot satisfy the quota. Still diagnose fixed-tail memory.
        return dict(**result, **replay(model, first, targets, active, t))
    routes = []
    for spend in (0, 1):
        mask = active.clone()
        mask[:, t + 1 :] = quota(scores[:, t + 1 :], threshold, b - spend, n - 1)
        routes.append(mask)
    exchange = (routes[0] != routes[1]).nonzero()
    if len(exchange) != 1:
        raise RuntimeError("Quota exchange invariant broken")
    zero, one = (replay(model, first, targets, route, t) for route in routes)
    omega = one["F"]["11"] - zero["F"]["11"]
    gain = zero["D"] + zero["phi_S"] + zero["phi_C"] - omega
    # On the u1 reference the opportunity cost is charged at S=C=0.
    one["Omega"] = one["F"]["00"] - zero["F"]["00"]
    result.update(zero, exchange=int(exchange[0, 1]), Omega=omega, Y=gain, u1=one)
    return result


@torch.inference_mode()
def diagnose(model, stream, seq, budget, threshold, samples=None, seed=42):
    if not len(stream) or seq < 1 or not 1 <= budget <= 2:
        raise ValueError("Invalid split, seq or budget")
    sums = np.zeros(3, dtype=np.float64)
    deep = 0
    rows = []
    interior_count = sampled_count = 0
    weighted = dict.fromkeys(("D", "phi_S", "phi_C", "interaction", "Omega", "Y"), 0.0)
    rng = np.random.default_rng(seed)
    for window, (x, y) in enumerate(examples(model, stream, seq)):
        first = model.first_pass(x)
        scores = model.gate_scores(first[1])
        length = x.size(1)
        number = round((budget - 1) * length)
        active = quota(scores, threshold, number, length)
        deep += int(active.sum())
        for i, mask in enumerate(
            (torch.zeros_like(active), torch.ones_like(active), active)
        ):
            sums[i] += ce(model.routed_head(*first, mask), y).double().sum().item()
        remaining = active[0].long().flip(0).cumsum(0).flip(0).tolist()
        pool = [t for t, b in enumerate(remaining) if 0 < b < length - t]
        n = len(pool)
        k = n if samples is None else min(samples, n)
        interior_count += n
        sampled_count += k
        positions = (
            range(length)
            if samples is None
            else sorted(rng.choice(pool, k, replace=False).tolist())
        )
        for t in positions:
            row = intervention(model, first, y, scores, threshold, active, t)
            # Inclusion probability k/n within this window. Forced positions
            # are reported in census mode but are outside the estimand.
            weight = 0.0 if row["Y"] is None else n / k
            if weight:
                for key in weighted:
                    weighted[key] += weight * row[key]
            rows.append(
                dict(window=window, offset=window * seq + t, weight=weight, **row)
            )
    one, two, gate = (sums / len(stream)).tolist()
    return dict(
        window_lotteries([one, two], [len(stream) - deep, deep], gate),
        interior_count=interior_count,
        sampled_count=sampled_count,
        interior_mean={
            key: value / interior_count if sampled_count else None
            for key, value in weighted.items()
        },
        interventions=rows,
    )


def markdown(report):
    def fmt(value):
        return "—" if value is None else f"{value:+.7f}"

    lines = [
        "# 因果価値診断（nats）",
        "",
        f"対象 {report['group']} / {report['tokens']} tokens / 平均 K {report['mean_k']:.6f}",
        "",
        "|固定1|固定2|ゲート|L12|L_hist|ゲート−L12|ゲート−L_hist|",
        "|---:|---:|---:|---:|---:|---:|---:|",
        "|"
        + "|".join(
            fmt(v)
            for v in [
                *report["fixed"],
                report["gate_ce"],
                report["L12"],
                report["L_hist"],
                report["gate_minus_L12"],
                report["gate_minus_hist"],
            ]
        )
        + "|",
        "",
        "正の寄与は損失減少。強制位置では後続を固定し、等予算比較を省略。位置は窓内で0始まり。",
        "",
        f"全内点平均（抽出確率の逆数で補正、標本 {report['sampled_count']} / 内点 {report['interior_count']}）",
        "",
        "|D|φS|φC|交互作用|Ω|Y|",
        "|---:|---:|---:|---:|---:|---:|",
        "|" + "|".join(fmt(v) for v in report["interior_mean"].values()) + "|",
        "",
        "|窓|位置|重み|D|φS|φC|交互作用|交換先|Ω|Y|",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["interventions"]:
        j = row["exchange"]
        lines.append(
            f"|{row['window']}|{row['t']}|{row['weight']:.5g}|{fmt(row['D'])}|{fmt(row['phi_S'])}|"
            f"{fmt(row['phi_C'])}|{fmt(row['interaction'])}|{j if j is not None else '—'}|"
            f"{fmt(row['Omega'])}|{fmt(row['Y'])}|"
        )
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    experiment_args(p)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--windows", type=int, help="Limit both baselines and interventions")
    p.add_argument(
        "--samples",
        type=int,
        help="Interior interventions/window (default all positions)",
    )
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)
    if (a.windows is not None and a.windows <= 0) or (
        a.samples is not None and a.samples < 0
    ):
        p.error("Need positive windows and nonnegative samples")
    model, stream, meta = load_experiment(
        a.checkpoint, a.data, a.group, a.device, a.gate, a.budget, a.threshold
    )
    if a.windows:
        stream = stream[: a.windows * meta["seq"]]
    report = diagnose(
        model, stream, meta["seq"], a.budget, meta["threshold"], a.samples, a.seed
    )
    report.update(
        meta, samples=a.samples, seed=a.seed, dtype=str(model.embed.weight.dtype)
    )
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "causal.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    (a.out / "causal.md").write_text(markdown(report), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "interventions"}))
    return report


if __name__ == "__main__":
    main()
