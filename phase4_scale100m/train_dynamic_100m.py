"""Fit a skip projection and small benefit estimator on a frozen two-pass model."""

import argparse
import math
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from distill_gate_100m import body_hash, ce
from dynamic_100m import BenefitGate, HaltProjection, second_input, shallow_logits
from dynamic_data_100m import (
    BUDGETS,
    batches,
    model_and_data,
    precision,
    save_policy,
    slots,
    write_json,
)
from train_section import sha


def amp(model):
    if model.freq.is_cuda:
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def deep_state(model, first):
    base, h, rope = first
    z = second_input(model, base, h)
    for layer in model.blocks[1:5]:
        z = layer(z, rope)
    return z


def decay(step, steps):
    return 0.08 + 0.92 * 0.5 * (1 + math.cos(math.pi * step / steps))


@torch.no_grad()
def fit_memory(model, halt, data, seq, batch, windows, ridge=0.003, exit_scale=0.0):
    """Regress all unrotated deep K,V from the normalized local shallow features.

    Reduce on device, solve a small regularized least squares problem in FP64
    on CPU. No token activation cache survives the pass.
    """
    if not windows:
        return
    if windows < 0 or windows * seq >= len(data) or ridge <= 0:
        raise ValueError("Need positive ridge and enough exit training windows")
    gram = cross = None
    count = 0
    for x, _ in batches(data[: windows * seq + 1], batch, model.freq.device, seq):
        with amp(model):
            base, h, rope = model.first_pass(x)
            deep = second_input(model, base, h)
            targets = []
            for block in model.blocks[1:5]:
                targets.append(F.linear(block.pre(deep), block.qkv.weight[halt.d :]))
                deep = block(deep, rope)
            if exit_scale:
                targets.append(deep - h)
        features = halt.features(base.float(), h.float()).flatten(0, 1)
        a = torch.cat((features, torch.ones_like(features[:, :1])), 1)
        b = torch.cat(targets, -1).flatten(0, 1).float()
        if gram is None:
            gram, cross = a.T @ a, a.T @ b
        else:
            gram.addmm_(a.T, a)
            cross.addmm_(a.T, b)
        count += x.numel()
    gram = gram.cpu().double() / count
    gram.diagonal().add_(ridge)
    weights = torch.linalg.solve(gram, cross.cpu().double() / count)
    if exit_scale:
        weights[:, -halt.d :].mul_(exit_scale)
    if not torch.isfinite(weights).all():
        raise ValueError("Nonfinite memory fit")
    rows = weights.size(1)
    halt.proj.weight[:rows].copy_(weights[:-1].T)
    halt.proj.bias[:rows].copy_(weights[-1])


def fit_exit(model, halt, data, seq, batch, mode, hard_weight, *, progress=0):
    """K2 soft targets + optional observed labels. No gradient enters the LM."""
    if mode == "none":
        return {}
    if (
        mode not in ("norm", "linear", "terminal", "linear_terminal")
        or not 0 <= hard_weight <= 1
    ):
        raise ValueError("Invalid exit mode or CE weight")
    if ("terminal" in mode) != (halt.last is not None):
        raise ValueError("Exit and terminal-layer configuration disagree")
    d = halt.d
    device = model.freq.device
    halt.requires_grad_(False)
    params = [{"params": [halt.gain.requires_grad_(True)], "peak": 0.001}]
    layer = model.blocks[-1]
    adapter = None
    if "linear" in mode:
        adapter = nn.Linear(halt.proj.in_features, d, device=device)
        with torch.no_grad():
            adapter.weight.copy_(halt.proj.weight[-d:])
            adapter.bias.copy_(halt.proj.bias[-d:])
        params.append({"params": adapter.parameters(), "peak": 1.3e-4})
    if halt.last is not None:
        layer = halt.last.requires_grad_(True)
        params.append({"params": layer.parameters(), "peak": 7e-5})
    opt = torch.optim.AdamW(params, betas=(0.9, 0.98), weight_decay=0.01)
    steps = math.ceil((len(data) - 1) / (seq * batch))
    total = 0
    for i, (x, y) in enumerate(batches(data, batch, device, seq)):
        for group in opt.param_groups:
            group["lr"] = group["peak"] * decay(i, steps)
        opt.zero_grad(set_to_none=True)
        with torch.no_grad(), amp(model):
            first = model.first_pass(x)
            base, h, rope = first
            if hard_weight < 1:
                teacher = model.head(deep_state(model, first), rope).float().softmax(-1)
        with amp(model):
            if adapter is not None:
                h = h + adapter(halt.features(base, h))
            hidden = model.final(layer(h, rope)) * halt.gain
            lp = F.linear(hidden, model.embed.weight).float().log_softmax(-1)
            loss = -hard_weight * lp.gather(-1, y[..., None]).mean()
            if hard_weight < 1:
                loss = loss - (1 - hard_weight) * (teacher * lp).sum(-1).mean()
        loss.backward()
        opt.step()
        total = total + loss.detach() * x.numel()
        del lp, loss
        if progress and (i + 1) % progress == 0:
            print("exit", i + 1, "/", steps, flush=True)
    if adapter is not None:
        with torch.no_grad():
            halt.proj.weight[-d:].copy_(adapter.weight)
            halt.proj.bias[-d:].copy_(adapter.bias)
    halt.zero_grad(set_to_none=True)
    halt.requires_grad_(False)
    return {"steps": steps, "objective": float(total) / (len(data) - 1)}


@torch.no_grad()
def benefit_targets(model, first, halt, y, raw=False):
    """Only training uses two vocab projections. Keep the KL direction explicit."""
    with amp(model):
        one = model.head(*first[1:]) if raw else shallow_logits(model, first, halt)
        two = model.head(deep_state(model, first), first[2])
    lp = one.float().log_softmax(-1)
    lq = two.float().log_softmax(-1)
    diff = lq - lp
    return {
        "kl": (lq.exp() * diff).sum(-1).clamp_min(0),
        "gain": diff.gather(-1, y[..., None]).squeeze(-1),
        "entropy": -(lp.exp() * lp).sum(-1),
    }


def fit_gates(model, halt, data, seq, batch, gates, *, raw=False, progress=0):
    """One streaming pass. Multiple gate ablations share the same teacher data."""
    device = model.freq.device
    opt = torch.optim.AdamW(
        [p for gate in gates.values() for p in gate.parameters()], lr=0.003
    )
    stats = dict.fromkeys(gates, 0)
    steps = math.ceil((len(data) - 1) / (seq * batch))
    for i, (x, y) in enumerate(batches(data, batch, device, seq)):
        with torch.no_grad(), amp(model):
            first = model.first_pass(x)
        target = benefit_targets(model, first, halt, y, raw)
        target["blend"] = target["kl"] + 0.25 * target["gain"]
        target["log_kl"] = torch.log(target["kl"] + 0.002)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = 0.003 * (
            0.15 + 0.85 * 0.5 * (1 + math.cos(math.pi * i / steps))
        )
        losses = []
        for name, gate in gates.items():
            label = target[name.split("/")[0]]
            label = (label - label.mean()) / (label.std(unbiased=False) + 1e-6)
            pred = gate(*first[:2])
            loss = F.mse_loss(pred, label)
            losses.append(loss)
            stats[name] = stats[name] + loss.detach() * x.numel()
        sum(losses).backward()
        opt.step()
        if progress and (i + 1) % progress == 0:
            print("gate", i + 1, "/", steps, flush=True)
    for gate in gates.values():
        gate.zero_grad(set_to_none=True)
        gate.eval().requires_grad_(False)
    return {
        "steps": steps,
        "mse": {k: float(v) / (len(data) - 1) for k, v in stats.items()},
    }


@torch.no_grad()
def calibrate(model, halt, gates, data, seq, batch, slot_fn=slots, horizon=0):
    """Thresholds and position controls are frozen before opening any test split."""
    if (len(data) - 1) % seq:
        raise ValueError("Use complete calibration windows")
    scores = {name: [] for name in gates}
    gains = []
    for x, y in batches(data, batch, model.freq.device, seq):
        first = model.first_pass(x)
        for name, gate in gates.items():
            scores[name].append(gate(*first[:2]).float().cpu())
        one = ce(shallow_logits(model, first, halt), y)
        two = ce(model.head(deep_state(model, first), first[2]), y)
        gains.append((one - two).cpu())
    position = torch.cat(gains).mean(0).tolist()
    result = {}
    for name, parts in scores.items():
        values = torch.cat(parts).flatten()
        cuts = {
            key: torch.quantile(values, 1 - slot_fn(key, seq) / seq).item()
            for key in BUDGETS
        }
        result[name] = {"thresholds": cuts, "position": position}
        if horizon:
            result[name].update(
                horizon=horizon,
                quantiles=torch.quantile(values, torch.linspace(0, 1, 1025)).tolist(),
            )
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--expect-tokens", type=int, help="Check a complete fixed snapshot")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    p.add_argument("--exit-windows", type=int, default=16384)
    p.add_argument("--gate-windows", type=int, default=16384)
    p.add_argument("--cal-windows", type=int, default=128)
    p.add_argument("--ridge-windows", type=int, default=256)
    p.add_argument(
        "--exit",
        choices=("none", "norm", "linear", "terminal", "linear_terminal"),
        default="linear",
    )
    p.add_argument("--hard-weight", type=float, default=0.2)
    p.add_argument(
        "--teacher", choices=("kl", "gain", "entropy", "blend", "log_kl"), default="kl"
    )
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--width", type=int, default=192)
    p.add_argument("--use-base", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--extra", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--raw-teacher", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--horizon",
        type=int,
        default=64,
        help="Past spend correction horizon (0 = static threshold)",
    )
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)
    if (
        min(a.width, a.batch) < 1
        or a.horizon < 0
        or not 0 <= a.ridge_windows <= a.exit_windows
        or not 0 <= a.hard_weight <= 1
    ):
        p.error("Invalid fit dimensions, ridge windows or hard weight")
    if a.out.exists():
        p.error("Use a new output directory")
    torch.manual_seed(a.seed)
    start = time.monotonic()
    model, parts, meta = model_and_data(
        a.checkpoint,
        a.data,
        a.device,
        a.exit_windows,
        a.gate_windows,
        a.cal_windows,
        a.expect_tokens,
    )
    before = body_hash(model)
    seq = meta["seq"]
    halt = HaltProjection(model, a.use_base, "terminal" in a.exit).requires_grad_(False)
    torch.manual_seed(a.seed)
    gate = BenefitGate(model.config.d_model, a.width, a.extra).to(model.freq.device)
    fit = {k: v for k, v in vars(a).items() if not isinstance(v, Path)}
    fit.update(body_sha256=before, torch=str(torch.__version__))
    fit_memory(model, halt, parts["exit"], seq, a.batch, a.ridge_windows)
    fit["exit_fit"] = fit_exit(
        model, halt, parts["exit"], seq, a.batch, a.exit, a.hard_weight, progress=256
    )
    print("exit", fit["exit_fit"], flush=True)
    fit["teacher_fit"] = fit_gates(
        model,
        halt,
        parts["gate"],
        seq,
        a.batch,
        {a.teacher: gate},
        raw=a.raw_teacher,
        progress=256,
    )
    print("teacher", fit["teacher_fit"], flush=True)
    if before != body_hash(model) or sha(a.checkpoint) != meta["checkpoint_sha256"]:
        raise RuntimeError("Source changed during fitting")
    model, halt = precision(model, halt)
    fit["dtype"] = str(model.embed.weight.dtype)
    cal = calibrate(
        model,
        halt,
        {"gate": gate},
        parts["calibration"],
        seq,
        a.batch,
        horizon=a.horizon,
    )["gate"]
    fit["seconds"] = time.monotonic() - start
    a.out.mkdir(parents=True, exist_ok=False)
    save_policy(a.out / "policy.pt", meta, halt, gate, cal, fit)
    write_json(
        a.out / "fit.json",
        {
            **meta,
            **fit,
            "thresholds": cal["thresholds"],
            "policy_sha256": sha(a.out / "policy.pt"),
        },
    )
    print("saved", a.out / "policy.pt", flush=True)
    return fit


if __name__ == "__main__":
    main()
