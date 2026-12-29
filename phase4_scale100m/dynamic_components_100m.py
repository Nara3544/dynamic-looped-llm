"""Paired, frozen-weight ablations for a two-exit model. No timed paths here."""

import copy
import math

import numpy as np
import torch

from distill_gate_100m import ce
from dynamic_100m import (
    BudgetFeedback,
    HaltProjection,
    Stops,
    exit_logits,
    last_hidden,
    route,
    shared,
    vocabulary,
)
from dynamic_data_100m import BUDGETS, batches, slots
from dynamic_quality_100m import mixed_logits


def arm_names(teacher, legacy):
    return (("old_entropy",) if legacy else ()) + (
        teacher + "_static",
        teacher + "_feedback",
        teacher + "_feedback_ridge",
        teacher + "_feedback_exit",
        "all_static",
        "all_final0",
        "all_final05",
        "all",
    )


def entropy_reference(model, path, digest):
    """Load the optional existing distill_gate_100m gate outside the backbone."""
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if obj.get("teacher") != "entropy" or obj.get("checkpoint_sha256") != digest:
        raise ValueError("Expected an entropy gate from the same checkpoint")
    scores = copy.deepcopy(model.gate).float().eval().requires_grad_(False)
    scores.load_state_dict(obj["gate"], strict=True)
    cuts = obj["thresholds"]
    if any(key not in cuts or not math.isfinite(cuts[key]) for key in BUDGETS) or any(
        not torch.isfinite(p).all() for p in scores.parameters()
    ):
        raise ValueError("Nonfinite or incomplete entropy reference")

    def predict(h):
        return scores(h.float()).squeeze(-1).float()

    return predict, cuts


def summarize_ablation(rows, arms, seed=42, draws=2000):
    data = np.asarray(rows, dtype=np.float64)
    if data.ndim != 2 or data.shape[1] != len(arms) + 1 or not np.isfinite(data).all():
        raise ValueError("Invalid ablation table")
    if draws < 0 or draws == 1 or (data[:, 0] < 1).any():
        raise ValueError("Invalid sample size")
    a = data.sum(0)
    means = a[1:] / a[0]
    samples = np.empty((draws, data.shape[1]))
    rng = np.random.default_rng(seed)
    for start in range(0, draws, 32):
        part = samples[start : start + 32]
        idx = rng.integers(len(data), size=(len(part), len(data)))
        part[:] = data[idx].sum(1)
    relative = (samples[:, [-1]] - samples[:, 1:]) / samples[:, [0]]
    return {
        "tokens": int(a[0]),
        "windows": len(rows),
        "ce": dict(zip(arms, means.tolist(), strict=True)),
        "all_minus_arm": dict(zip(arms, (means[-1] - means).tolist(), strict=True)),
        "ci95_all_minus_arm": dict(
            zip(
                arms,
                np.quantile(relative, [0.025, 0.975], axis=0).T.tolist(),
                strict=True,
            )
        )
        if draws and len(rows) > 1
        else dict.fromkeys(arms),
    }


@torch.inference_mode()
def compare_components(
    model,
    stream,
    halt,
    gate,
    cal,
    seq,
    batch,
    *,
    legacy=None,
    slot_fn=slots,
    seed=42,
    draws=2000,
    teacher="gate",
):
    if halt.last is not None:
        raise ValueError("This diagnostic compares the shared final layer")
    curve = BudgetFeedback.from_calibration(cal)
    default = HaltProjection(model).requires_grad_(False)
    rows = {k: [] for k in BUDGETS}
    arms = arm_names(teacher, legacy is not None)
    for x, y in batches(stream, batch, model.freq.device, seq):
        f = model.first_pass(x)
        scores = gate(*f[:2])
        baseline = legacy[0](f[1]) if legacy is not None else None
        stops = halt(*f[:2])
        plain = default(*f[:2])
        width = x.size(1)
        for key in BUDGETS:
            count = slot_fn(key, width)
            th = cal["thresholds"][key]
            initial = [] if legacy is None else [route(baseline, legacy[1][key], count)]
            static = route(scores, th, count)
            mask = route(scores, th, count, curve)
            if not (torch.stack([*initial, static, mask]).sum(2) == count).all():
                raise RuntimeError("Budget mismatch")
            losses = []

            def log(logits, y=y, losses=losses):
                losses.append(ce(logits, y).cpu().double().sum(1))

            for vote in (*initial, static, mask):
                log(model.routed_head(*f, vote))
            deep = shared(model, f, stops, mask)
            ridge = Stops(stops.memory, f[1])
            log(vocabulary(model, last_hidden(model, f, ridge, mask, deep)))
            log(mixed_logits(model, f, halt, Stops(plain.memory, stops.exit), mask))
            log(mixed_logits(model, f, halt, stops, static))
            for fraction in (0.0, 0.5, 1.0):
                h = last_hidden(model, f, stops, mask, deep, fraction)
                log(exit_logits(model, halt, mask, h))
            for values in torch.stack(losses, -1).tolist():
                rows[key].append([width, *values])
    return {k: summarize_ablation(v, arms, seed, draws) for k, v in rows.items()}, rows
