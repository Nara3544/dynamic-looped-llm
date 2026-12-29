"""Paired teacher-forced comparisons for a causal B=1 two-exit policy."""

import numpy as np
import torch

from distill_gate_100m import LIMIT, ce
from dynamic_100m import (
    BudgetFeedback,
    exit_logits,
    last_hidden,
    route,
    shallow_logits,
    shared,
    vocabulary,
)
from dynamic_data_100m import BUDGETS, batches, slots
from train_dynamic_100m import deep_state

WINDOW_COLUMNS = (
    "tokens",
    "deep",
    "sum_k1",
    "sum_k2",
    "sum_adapted_k1",
    "sum_dynamic",
    "sum_position",
    "mean_sum_shuffle",
    "sum_selected_endpoints",
    "sum_adapted_k2",
)


def _metrics(totals):
    n, count, fixed1, fixed2, adapted, actual, position, shuffled, chosen = totals[
        :, :9
    ].T
    calibrated_two = totals[:, 9] if totals.shape[1] == 10 else fixed2
    p = count / n
    lottery = ((1 - p) * fixed1 + p * fixed2) / n
    calibrated = ((1 - p) * adapted + p * calibrated_two) / n
    return {
        "mean_k": 1 + p,
        "ce": actual / n,
        "position_ce": position / n,
        "shuffle_ce": shuffled / n,
        "L12": lottery,
        "adapted_L12": calibrated,
        "minus_L12": actual / n - lottery,
        "minus_adapted_L12": actual / n - calibrated,
        "minus_position": (actual - position) / n,
        "minus_shuffle": (actual - shuffled) / n,
        "minus_fixed2": (actual - fixed2) / n,
        "exit_effect": calibrated - lottery,
        "selection_effect": chosen / n - calibrated,
        "history_effect": (actual - chosen) / n,
    }


def summarize(windows, repeats, seed):
    """Resample entire paired windows, recomputing the exact token weights and p."""
    data = np.asarray(windows, dtype=np.float64)
    if (
        data.ndim != 2
        or data.shape[1] not in (9, 10)
        or not len(data)
        or not np.isfinite(data).all()
        or (data[:, 0] < 1).any()
        or (data[:, 1] < 0).any()
        or (data[:, 1] > data[:, 0]).any()
        or repeats < 0
        or repeats == 1
    ):
        raise ValueError("Need finite nonempty windows and zero or >=2 resamples")
    totals = data.sum(0, keepdims=True)
    metrics = _metrics(totals)
    row = {k: v.item() for k, v in metrics.items()}
    row.update(windows=len(data), tokens=int(totals[0, 0]), deep=int(totals[0, 1]))
    row["beats_controls"] = all(
        row[key] < 0
        for key in ("minus_L12", "minus_adapted_L12", "minus_position", "minus_shuffle")
    )
    row["quality_pass"] = row["beats_controls"] and row["minus_fixed2"] <= LIMIT
    keys = [k for k in metrics if k.startswith("minus_")]
    row["ci95"] = dict.fromkeys(keys)
    if repeats and len(data) > 1:
        rng = np.random.default_rng(seed)
        sample = np.empty((repeats, data.shape[1]))
        for i in range(0, repeats, 32):
            part = sample[i : i + 32]
            ix = rng.integers(len(data), size=(len(part), len(data)))
            part[:] = data[ix].sum(1)
        resampled = _metrics(sample)
        row["ci95"] = {
            k: np.quantile(resampled[k], [0.025, 0.975]).tolist() for k in keys
        }
    row["paired_controls_ci95_below_zero"] = all(
        row["ci95"][k] is not None and row["ci95"][k][1] < 0
        for k in ("minus_L12", "minus_adapted_L12", "minus_position", "minus_shuffle")
    )
    return row


def mixed_logits(model, first, halt, stops, mask, fraction=1.0):
    deep = shared(model, first, stops, mask)
    hidden = last_hidden(model, first, stops, mask, deep, fraction, halt.last)
    return exit_logits(model, halt, mask, hidden)


@torch.inference_mode()
def evaluate(
    model,
    stream,
    seq,
    batch,
    halt,
    gate,
    calibration,
    *,
    seed=42,
    repeats=2000,
    slot_fn=slots,
    shuffle_count=3,
    fraction=1.0,
):
    """Quality and controls use identical exits, public memories and per-row counts."""
    if shuffle_count < 1:
        raise ValueError("Need at least one shuffle")
    if not 0 <= fraction <= 1 or (fraction != 1.0 and halt.last is not None):
        raise ValueError("Invalid choice of public final KV")
    device = model.freq.device
    feedback = BudgetFeedback.from_calibration(calibration)
    positions = torch.tensor(calibration["position"])
    rngs = [np.random.default_rng(seed + i) for i in range(shuffle_count)]
    rows = {key: [] for key in BUDGETS}
    fixed = np.zeros(4, dtype=np.float64)
    for x, y in batches(stream, batch, device, seq):
        width = x.size(1)
        first = model.first_pass(x)
        scores = gate(*first[:2])
        stops = halt(*first[:2])
        one = ce(model.head(*first[1:]), y)
        deep = deep_state(model, first)
        two = ce(model.head(deep, first[2]), y)
        adapted = ce(shallow_logits(model, first, halt), y)
        deployed_two = two
        if fraction != 1.0:
            full = torch.ones_like(x, dtype=torch.bool)
            hidden = last_hidden(model, first, stops, full, deep, fraction)
            deployed_two = ce(vocabulary(model, hidden), y)
        fixed += (
            torch.stack([one, two, adapted, deployed_two])
            .cpu()
            .double()
            .sum((1, 2))
            .numpy()
        )
        ranking = (
            positions[:width].argsort(descending=True, stable=True).argsort().to(device)
        )
        permutations = [
            torch.tensor(np.stack([rng.permutation(width) for _ in x]), device=device)
            for rng in rngs
        ]
        for key in BUDGETS:
            n = slot_fn(key, width)
            active = route(scores, calibration["thresholds"][key], n, feedback)
            masks = [
                active,
                (ranking < n)[None].expand_as(active),
                *[p < n for p in permutations],
            ]
            if not (torch.stack(masks).sum(-1) == n).all():
                raise RuntimeError("Mismatched control budget")
            losses = [
                ce(mixed_logits(model, first, halt, stops, mask, fraction), y)
                for mask in masks
            ]
            chosen = torch.where(active, deployed_two, adapted)
            packed = torch.stack(
                [
                    one,
                    two,
                    adapted,
                    *losses[:2],
                    torch.stack(losses[2:]).mean(0),
                    chosen,
                    deployed_two,
                ],
                -1,
            )
            for sums in packed.cpu().double().sum(1).tolist():
                rows[key].append([width, n, *sums])
    count = len(stream) - 1
    one, two, adapted, deployed_two = (fixed / count).tolist()
    return {
        "tokens": count,
        "k1_ce": one,
        "k2_ce": two,
        "adapted_k1_ce": adapted,
        "adapted_k2_ce": deployed_two,
        "final_kv_fraction": fraction,
        "shuffle_count": shuffle_count,
        "window_columns": list(WINDOW_COLUMNS),
        "bootstrap": {"repeats": repeats, "seed": seed, "unit": "paired_window"},
        "rows": {key: summarize(roll, repeats, seed) for key, roll in rows.items()},
        "window_sums": rows,
    }
