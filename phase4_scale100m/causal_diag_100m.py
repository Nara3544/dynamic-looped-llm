"""Teacher-forced two-exit interventions and window lotteries (report §§1, 7)."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from distill_gate_100m import GROUPS, ce, examples
from exact_loop_100m import _read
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
def shared_only_head(model, first, active):
    """Keep routed shared KV. Only the final block publishes K=1 to later queries."""
    _, shallow, rope = first
    current = _shared(model, first, active)
    # Private diagonal includes the current query's own routed K,V. Using
    # shallow KV on the diagonal would also change the immediate prediction.
    publish_deep = torch.zeros_like(active)[:, None, :, None]
    hidden, _ = _read(model.blocks[-1], current, shallow, publish_deep, rope)
    return F.linear(model.final(hidden), model.embed.weight)


INTERIOR = (
    "D",
    "phi_S",
    "phi_C",
    "interaction",
    "Omega",
    "Y",
    "shared_memory_gain",
    "shallow_final_gain",
)


def _estimates(totals):
    """Rows are summed window statistics, including short final windows."""
    tokens, deep, one, two, gate, hybrid, routed, weight, *values = totals.T
    p = deep / tokens
    l12 = ((1 - p) * one + p * two) / tokens
    ce_stats = {
        "gate_minus_L12": gate / tokens - l12,
        "shared_only_ce": hybrid / tokens,
        "shared_only_minus_k2": (hybrid - two) / tokens,
        "routed_shared_only_ce": routed / tokens,
        "routed_shared_only_minus_gate": (routed - gate) / tokens,
        "routed_shared_only_minus_L12": routed / tokens - l12,
    }
    denom = np.where(weight > 0, weight, np.nan)
    return ce_stats, {k: v / denom for k, v in zip(INTERIOR, values)}


def _summarize(windows, repeats, seed):
    # Draw paired windows, never individual interventions or destinations.
    table = np.asarray(windows, dtype=np.float64)
    estimates, means = _estimates(table.sum(axis=0, keepdims=True))
    intervals = dict.fromkeys([*estimates, *means])
    n = len(table)
    if repeats and n > 1:
        # Separate this stream from within-window position sampling.
        rng = np.random.default_rng([seed, 1])
        draws = np.empty((repeats, table.shape[1]))
        for start in range(0, repeats, 32):
            part = draws[start : start + 32]
            ix = rng.integers(n, size=(len(part), n))
            part[:] = table[ix].sum(axis=1)
        losses, effects = _estimates(draws)
        # A single contributing cluster cannot identify between-window variance.
        if np.count_nonzero(table[:, 7]) >= 2:
            losses.update(effects)
        for key, sample in losses.items():
            sample = sample[np.isfinite(sample)]
            if len(sample) >= 2:
                intervals[key] = np.quantile(sample, [0.025, 0.975]).tolist()
    return {
        **{key: value.item() for key, value in estimates.items()},
        "interior_mean": {
            key: v.item() if np.isfinite(v.item()) else None for key, v in means.items()
        },
        "windows": n,
        "bootstrap_repeats": repeats,
        "ci95": intervals,
    }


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
        # Same suffix, deep prediction at t. Only the memory for t+1: differs.
        "shared_memory_gain": a - c,
        "shallow_final_gain": d - c,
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
def diagnose(
    model, stream, seq, budget, threshold, samples=None, seed=42, bootstrap=2000
):
    if not len(stream) or seq < 1 or not 1 <= budget <= 2:
        raise ValueError("Invalid split, seq or budget")
    if bootstrap < 0 or bootstrap == 1 or (samples is not None and samples < 0):
        raise ValueError(
            "Need nonnegative samples and zero or at least two bootstrap repeats"
        )
    windows, unique = [], []
    deep = 0
    rows = []
    interior_count = sampled_count = 0
    rng = np.random.default_rng(seed)
    for window, (x, y) in enumerate(examples(model, stream, seq)):
        first = model.first_pass(x)
        scores = model.gate_scores(first[1])
        length = x.size(1)
        number = round((budget - 1) * length)
        active = quota(scores, threshold, number, length)
        deep += int(active.sum())
        full = torch.ones_like(active)
        losses = [
            ce(model.routed_head(*first, mask), y).double().sum().item()
            for mask in (torch.zeros_like(active), full, active)
        ]
        losses.extend(
            ce(shared_only_head(model, first, mask), y).double().sum().item()
            for mask in (full, active)
        )
        weighted = dict.fromkeys(INTERIOR, 0.0)
        destinations = set()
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
                destinations.add(row["exchange"])
                for key in weighted:
                    weighted[key] += weight * row[key]
            rows.append(
                dict(window=window, offset=window * seq + t, weight=weight, **row)
            )
        unique.append(len(destinations))
        windows.append([length, number, *losses, n if k else 0, *weighted.values()])
    one, two, gate = np.sum(windows, axis=0)[2:5] / len(stream)
    return dict(
        window_lotteries([one, two], [len(stream) - deep, deep], gate),
        seq=seq,
        interior_count=interior_count,
        sampled_count=sampled_count,
        exchange_unique_per_window=unique,
        exchange_unique_histogram={
            str(k): v for k, v in sorted(Counter(unique).items())
        },
        exchange_unique_total=sum(unique),
        exchange_unique_max=max(unique),
        **_summarize(windows, bootstrap, seed),
        interventions=rows,
    )


def markdown(report):
    def fmt(value):
        return "—" if value is None else f"{value:+.7f}"

    lines = [
        "# 因果価値診断（nats）",
        "",
        f"対象 {report['group']} / {report['tokens']} tokens / 窓長 {report['seq']} / 平均 K {report['mean_k']:.6f}",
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
        "|" + "|".join(fmt(report["interior_mean"][k]) for k in INTERIOR[:6]) + "|",
        "",
        (
            f"交換先のユニーク数（窓・位置の組）は計 {report['exchange_unique_total']}、"
            f"窓内最大 {report['exchange_unique_max']}。件数別の窓数 {report['exchange_unique_histogram']}"
        ),
        "",
        (
            f"窓単位のペアードブートストラップ（{report['windows']} 窓、"
            f"{report['bootstrap_repeats']} 回）。区間を推定できない場合は —。"
        ),
        (
            "shared_only は全位置で現在と共有 KV が深く、未来用の最終層 KV のみ浅い。"
            "routed はゲートの深い位置だけに適用。CE 差は負が改善。"
        ),
        (
            "単一位置の記憶利得は同じ後続で shared_memory_gain = F00−F10、"
            "shallow_final_gain = F11−F10。正が改善。"
        ),
        "",
        "|指標|推定値|95% CI 下限|上限|",
        "|---|---:|---:|---:|",
    ]
    for key, interval in report["ci95"].items():
        estimate = report["interior_mean"].get(key, report.get(key))
        lo, hi = interval or (None, None)
        lines.append(f"|{key}|{fmt(estimate)}|{fmt(lo)}|{fmt(hi)}|")
    lines += [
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
    p.add_argument(
        "--bootstrap", type=int, default=2000, help="Window resamples (0 disables)"
    )
    p.add_argument(
        "--preset",
        choices=["512x4"],
        help="Require 512 full windows, sample up to four interior positions each",
    )
    p.add_argument(
        "--window-size",
        type=int,
        help="Optional shorter diagnostic context; defaults to checkpoint seq",
    )
    a = p.parse_args(argv)
    if a.preset:
        if a.windows is not None or a.samples is not None:
            p.error("Use either --preset or --windows/--samples")
        a.windows, a.samples = 512, 4
    if a.bootstrap < 0 or a.bootstrap == 1:
        p.error("Need zero or at least two bootstrap repeats")
    if (a.windows is not None and a.windows <= 0) or (
        a.samples is not None and a.samples < 0
    ):
        p.error("Need positive windows and nonnegative samples")
    model, stream, meta = load_experiment(
        a.checkpoint, a.data, a.group, a.device, a.gate, a.budget, a.threshold
    )
    meta["checkpoint_seq"] = meta["seq"]
    if a.window_size is not None:
        if not 1 <= a.window_size <= meta["seq"]:
            p.error("Window size must be between 1 and checkpoint seq")
        meta["seq"] = a.window_size
    if a.preset and len(stream) < a.windows * meta["seq"]:
        p.error(
            f"512x4 requires {a.windows * meta['seq']} tokens, got {len(stream)}. "
            "Use --window-size for shorter contexts or --windows and --samples for fewer windows."
        )
    if a.windows:
        stream = stream[: a.windows * meta["seq"]]
    report = diagnose(
        model,
        stream,
        meta["seq"],
        a.budget,
        meta["threshold"],
        a.samples,
        a.seed,
        a.bootstrap,
    )
    report.update(
        meta,
        samples=a.samples,
        preset=a.preset,
        seed=a.seed,
        dtype=str(model.embed.weight.dtype),
    )
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "causal.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    (a.out / "causal.md").write_text(markdown(report), encoding="utf-8")
    detail = {"interventions", "exchange_unique_per_window"}
    print(json.dumps({k: v for k, v in report.items() if k not in detail}))
    return report


if __name__ == "__main__":
    main()
