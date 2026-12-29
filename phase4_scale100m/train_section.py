"""One torchrun process per GPU. Checkpoints are taken only at update boundaries."""

import argparse
import hashlib
import json
import math
import os
import random
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from model_100m import MODELS, Config


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rng_state(device):
    kind, keys, pos, gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (kind, keys.tolist(), pos, gauss, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def schedule(step, total):
    warm = max(1, total // 50)
    if step < warm:
        return (step + 1) / warm
    return (
        0.1
        + 0.9
        * (1 + math.cos(math.pi * min(1, (step - warm) / max(1, total - warm))))
        / 2
    )


def batch(data, offset, count, width, seq, device):
    # Every stored token is a label exactly once. The shard starts with EOS as context.
    buf = np.zeros(width + 1, dtype=np.int64)
    if count:
        buf[0] = data[offset - 1] if offset else 0
        buf[1 : count + 1] = data[offset : offset + count]
    z = torch.from_numpy(buf).to(device)
    x = z[:-1].view(-1, seq)
    y = z[1:].clone()
    y[count:] = -100
    return x, y.view_as(x)


def wsd_schedule(tokens, batch_tokens, warmup, decay_start, decay_end):
    """Multiplier for the next update, based on successful, unpadded labels."""
    if tokens < warmup:
        return min(1.0, (tokens + batch_tokens) / warmup)
    if tokens <= decay_start:
        return 1.0
    progress = min(1.0, (tokens - decay_start) / (decay_end - decay_start))
    return 0.1 + 0.45 * (1 + math.cos(math.pi * progress))


def stages(size, count=5):
    splits = {str(i + 1): (i, 0, size) for i in range(count)}
    if count == 5:  # Original 1B relay checkpoints split the last shard.
        splits["5"] = (4, 0, size // 2)
        splits["5b"] = (4, size // 2, size)
    return splits


BRANCH_D = (0.4, 0.3, 0.2, 0.1)


def depth_plan(n, probs, seed, short_tail):
    """Deterministic per-section permutation, indexed by successful updates."""
    if probs == BRANCH_D:
        # Enforce mean K=2 exactly, including a possible short final update.
        three, four = round(n * 0.2), round(n * 0.1)
        one = three + 2 * four
        counts = [one, n - one - three - four, three, four]
    else:
        exact = [n * p for p in probs]
        counts = [int(v) for v in exact]
        order = sorted(range(4), key=lambda i: exact[i] - counts[i], reverse=True)
        for i in order[: n - sum(counts)]:
            counts[i] += 1
    tail = short_tail and probs == BRANCH_D
    if tail:
        counts[1] -= 1
    plan = [k for k, count in enumerate(counts, 1) for _ in range(count)]
    random.Random(seed).shuffle(plan)
    if tail:
        plan.append(2)
    return plan


def flops_per_token(model, seq, k):
    """Useful matmul FLOPs including causal attention, forward and backward."""
    d = model.config.d_model
    cost = model.embed.weight.numel()
    for j, block in enumerate(model.blocks):
        repeats = 1 if j in (0, 5) else k
        cost += repeats * (
            seq * d + sum(p.numel() for p in block.parameters() if p.ndim == 2)
        )
    if k > 1:
        cost += (k - 1) * model.inject.weight.numel()
    return 6 * cost


def legacy_depth_tokens(
    metrics, splits, batch_tokens, seed, branch, branch_after, variant
):
    # Legacy histograms count updates. Only completed short tails need correction.
    counts = [n * batch_tokens for n in metrics["k_hist"]]
    step = 0
    for i, left, right in splits.values():
        step += math.ceil((right - left) / batch_tokens)
        if step > sum(metrics["k_hist"]):
            break
        k = 1 if variant == "dense" else 2
        if branch == "dynamic" and i >= branch_after:
            k = random.Random(seed + step - 1).randint(1, 4)
        counts[k - 1] -= (left - right) % batch_tokens
    if sum(counts) != metrics["tokens"] or min(counts) < 0:
        raise ValueError("Inconsistent legacy depth histogram")
    return counts


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("run"))
    p.add_argument("--resume", type=Path)
    p.add_argument("--section", default="1")
    p.add_argument("--variant", choices=MODELS, default="looped")
    p.add_argument(
        "--compile", action="store_true", help="wrap the model in torch.compile"
    )
    p.add_argument("--lr-schedule", choices=["cosine", "wsd"], default="cosine")
    p.add_argument("--warmup-tokens", type=int, default=40_000_000)
    p.add_argument("--decay-start-tokens", type=int, default=1_600_000_000)
    p.add_argument("--decay-end-tokens", type=int, default=2_000_000_000)
    p.add_argument("--branch", choices=["fixed", "dynamic"], default="fixed")
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--k-schedule", choices=["uniform", "branch_d"], default="uniform"
    )
    group.add_argument("--k-probs", help="K=1,2,3,4 probabilities, summing to one")
    p.add_argument("--allow-memory-config-change", action="store_true")
    p.add_argument("--benchmark", type=int, default=0, metavar="UPDATES")
    p.add_argument(
        "--max-updates",
        type=int,
        default=0,
        help="stop after N successful updates in this invocation",
    )
    p.add_argument(
        "--minutes", type=float, default=240, help="soft wall limit, 0 disables"
    )
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--seq", type=int, default=512)
    p.add_argument("--micro", type=int, default=2)
    p.add_argument("--batch-tokens", type=int, default=32768)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--amp", choices=["auto", "fp16", "bf16", "fp32"], default="auto")
    p.add_argument("--checkpoint", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--tiny", action="store_true", help="smoke tests only")
    a = p.parse_args(argv)
    if (
        min(a.micro, a.seq, a.batch_tokens, a.lr, a.save_every) <= 0
        or min(a.benchmark, a.minutes, a.max_updates) < 0
    ):
        p.error("Invalid training limits")
    if a.k_probs is not None:
        try:
            a.k_probs = tuple(map(float, a.k_probs.split(",")))
        except ValueError:
            p.error("Invalid K probabilities")
        if (
            len(a.k_probs) != 4
            or not all(0 <= x <= 1 for x in a.k_probs)
            or not math.isclose(sum(a.k_probs), 1)
        ):
            p.error("Need four nonnegative K probabilities summing to one")
    elif a.k_schedule == "branch_d":
        a.k_probs = BRANCH_D
    if a.k_probs and a.branch != "dynamic":
        p.error("K probabilities require --branch dynamic")
    if a.variant == "dense" and a.branch == "dynamic":
        p.error("Dense requires --branch fixed")
    if a.lr_schedule == "wsd" and not (
        0 <= a.warmup_tokens <= a.decay_start_tokens < a.decay_end_tokens
    ):
        p.error("Require 0 <= warmup <= decay start < decay end")
    return a


def run(a):
    start = time.monotonic()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    gpu = not a.cpu and torch.cuda.is_available()
    device = (
        torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        if gpu
        else torch.device("cpu")
    )
    if a.deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
    if gpu:
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if gpu else "gloo")
    if a.amp == "auto":
        a.amp = (
            ("bf16" if torch.cuda.is_bf16_supported() else "fp16") if gpu else "fp32"
        )
    if a.amp == "fp16" and not gpu:
        raise ValueError("Use FP32 on CPU")
    if a.amp == "bf16" and gpu and not torch.cuda.is_bf16_supported():
        raise ValueError("BF16 unsupported")
    width = a.seq * a.micro
    if a.batch_tokens % (world * width):
        raise ValueError("batch-tokens must be a multiple of world * micro * seq")
    manifest = a.data / "manifest.json"
    meta = json.loads(manifest.read_text())
    size = meta["shard_tokens"]
    count = len(meta["shards"])
    splits = stages(size, count)
    branch_after = meta.get("branch_after", 4)
    if a.section not in splits or not 0 <= branch_after < count:
        raise ValueError("Invalid section or branch point for this manifest")
    i, lo, hi = splits[a.section]
    if a.branch == "dynamic" and i < branch_after:
        raise ValueError("Dynamic branch before the branch point")
    plan = None
    if a.k_probs:
        plan = depth_plan(
            math.ceil((hi - lo) / a.batch_tokens),
            a.k_probs,
            a.seed + i,
            bool((hi - lo) % a.batch_tokens),
        )
    cfg = Config(32, 4, 2, 64, meta["vocab_size"]) if a.tiny else Config()
    if meta["vocab_size"] != cfg.vocab_size or meta["eos"] != 0:
        raise ValueError("Incompatible shard format")
    if sha(a.data / "tokenizer.json") != meta["tokenizer"]:
        raise ValueError("Tokenizer mismatch")
    file = a.data / f"section{i + 1}.bin"
    if file.stat().st_size != 2 * size or sha(file) != meta["shards"][i]["sha256"]:
        raise ValueError("Corrupt shard")
    data = np.memmap(file, mode="r", dtype="<u2")
    if data.max() >= cfg.vocab_size:
        raise ValueError("Invalid token ID")
    signature = dict(
        format=1,
        variant=a.variant,
        lr_schedule=a.lr_schedule,
        config=asdict(cfg),
        tokenizer=meta["tokenizer"],
        data=sha(manifest),
        world=world,
        device=device.type,
        **{
            k: vars(a)[k]
            for k in [
                "micro",
                "seq",
                "batch_tokens",
                "amp",
                "lr",
                "seed",
                "checkpoint",
                "deterministic",
            ]
        },
    )
    if a.lr_schedule == "wsd":
        signature.update(
            warmup_tokens=a.warmup_tokens,
            decay_start_tokens=a.decay_start_tokens,
            decay_end_tokens=a.decay_end_tokens,
        )
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    model = MODELS[a.variant](cfg, a.checkpoint).to(device)
    if a.compile:
        model = torch.compile(model)
    # Keep DDP and Dynamo wrapper prefixes out of all persistent state.
    raw_model = model._orig_mod if a.compile else model
    net = (
        DDP(
            model,
            device_ids=[device.index] if gpu else None,
            find_unused_parameters=True,
            gradient_as_bucket_view=True,
            broadcast_buffers=False,
        )
        if world > 1
        else model
    )
    params = [p for p in raw_model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in params if p.ndim > 1], "weight_decay": 0.1},
            {"params": [p for p in params if p.ndim <= 1], "weight_decay": 0.0},
        ],
        lr=a.lr,
        betas=(0.9, 0.95),
        foreach=False,
        fused=gpu,
    )
    total = sum(math.ceil((r - l) / a.batch_tokens) for _, l, r in splits.values())
    scaler = torch.amp.GradScaler("cuda", enabled=a.amp == "fp16", init_scale=4096)
    cursor = lo
    step = 0
    metrics = {"loss_sum": 0.0, "tokens": 0, "overflows": 0, "k_hist": [0] * 4}

    costs = [
        flops_per_token(raw_model, a.seq, k if a.variant == "looped" else 1)
        for k in range(1, 5)
    ]

    def multiplier(n):
        if a.lr_schedule == "wsd":
            return wsd_schedule(
                metrics["tokens"],
                a.batch_tokens,
                a.warmup_tokens,
                a.decay_start_tokens,
                a.decay_end_tokens,
            )
        return schedule(n, total)

    sched = torch.optim.lr_scheduler.LambdaLR(opt, multiplier)
    if a.resume:
        saved = torch.load(a.resume, map_location="cpu", weights_only=True)
        prev_sig = {"variant": "looped", "lr_schedule": "cosine", **saved["signature"]}
        # Either plan has exactly the same LR history up to the earlier decay.
        if a.lr_schedule == prev_sig["lr_schedule"] == "wsd" and saved["metrics"][
            "tokens"
        ] <= min(a.decay_start_tokens, prev_sig["decay_start_tokens"]):
            prev_sig.update(
                decay_start_tokens=a.decay_start_tokens,
                decay_end_tokens=a.decay_end_tokens,
            )
        if a.allow_memory_config_change:
            prev_sig.update(micro=a.micro, checkpoint=a.checkpoint)
        if prev_sig != signature:
            raise ValueError("Incompatible data, model or execution settings")
        previous = saved["section"]
        pos = saved["cursor"]
        si, left, right = splits[previous]
        if not left <= pos <= right or saved["metrics"]["tokens"] != si * size + pos:
            raise ValueError("Invalid cursor")
        if previous == a.section:
            cursor = pos
        elif pos != right or si * size + pos != i * size + lo:
            raise ValueError("Section gap or incomplete predecessor")
        if si >= branch_after and saved["branch"] != a.branch:
            raise ValueError("Branch mismatch")
        step, metrics = saved["step"], saved["metrics"]
        if si >= branch_after and metrics.get("k_probs") != a.k_probs:
            raise ValueError("Branch depth schedule mismatch")
        raw_model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        sched.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        restore(saved["rng"][rank], device)
        del saved
    elif a.section != "1":
        raise ValueError("Need predecessor checkpoint")
    # An older binary can resume a default run and leave additive counters stale.
    if "k_tokens" not in metrics or sum(metrics["k_tokens"]) != metrics["tokens"]:
        metrics["k_tokens"] = legacy_depth_tokens(
            metrics, splits, a.batch_tokens, a.seed, a.branch, branch_after, a.variant
        )
    metrics["train_flops"] = sum(t * c for t, c in zip(metrics["k_tokens"], costs))
    if a.k_probs:
        metrics["k_probs"] = a.k_probs
    if cursor == hi:
        raise ValueError("Already completed this section")
    if not a.benchmark:
        a.out.mkdir(parents=True, exist_ok=True)

    def save():
        local = rng_state(device)
        states = [None] * world
        if world > 1:
            dist.all_gather_object(states, local)
        else:
            states[0] = local
        if rank == 0:
            temp = a.out / "latest.pt.tmp"
            torch.save(
                {
                    "signature": signature,
                    "section": a.section,
                    "branch": a.branch,
                    "cursor": cursor,
                    "step": step,
                    "model": raw_model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(),
                    "scaler": scaler.state_dict(),
                    "rng": states,
                    "metrics": metrics,
                    "complete": cursor == hi,
                },
                temp,
            )
            os.replace(temp, a.out / "latest.pt")
        if world > 1:
            dist.barrier()

    def report(row, echo=True):
        row.update(
            variant=a.variant, compile=a.compile, lr_schedule=a.lr_schedule, amp=a.amp
        )
        if gpu and not a.benchmark:
            row.update(
                rank0_peak_allocated_mib=torch.cuda.max_memory_allocated(device)
                / 2**20,
                rank0_peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20,
            )
        if rank == 0:
            if echo:
                print(json.dumps(row), flush=True)
            if not a.benchmark:
                with (a.out / "metrics.jsonl").open("a") as f:
                    f.write(json.dumps(row) + "\n")

    if gpu:
        torch.cuda.reset_peak_memory_stats()
    warmup = 2 if a.benchmark else 0
    if a.benchmark and hi - cursor < (a.benchmark + warmup) * a.batch_tokens:
        raise ValueError("Not enough tokens for the benchmark")
    tick = time.monotonic()
    updates = measured = failures = 0
    while cursor < hi:
        b = min(hi - cursor, a.batch_tokens)
        k = 1 if a.variant == "dense" else 2
        if plan is not None:
            k = plan[(cursor - lo) // a.batch_tokens]
        elif a.branch == "dynamic":
            k = random.Random(a.seed + step).randint(1, 4)
        opt.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=device)
        for j in range(0, b, width * world):
            offset = j + rank * width
            n = max(0, min(b - offset, width))
            x, y = batch(data, cursor + offset, n, width, a.seq, device)
            sync = world == 1 or j + world * width >= b
            with nullcontext() if sync else net.no_sync():
                with torch.autocast(
                    device.type,
                    dtype={
                        "fp16": torch.float16,
                        "bf16": torch.bfloat16,
                        "fp32": torch.float32,
                    }[a.amp],
                    enabled=a.amp != "fp32",
                ):
                    loss = net(x, y, k=k)
                loss_sum += loss.detach().float() * n
                scaler.scale(loss * (n * world / b)).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(
            params, 1.0, error_if_nonfinite=not scaler.is_enabled()
        )
        old = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() < old:
            failures += 1
            metrics["overflows"] += 1
            if failures >= 12:
                raise FloatingPointError("Persistent overflow")
            continue  # retry same labels and K
        failures = 0
        if world > 1:
            dist.all_reduce(loss_sum)
        value = loss_sum.item()
        if not math.isfinite(value):
            raise FloatingPointError("Non-finite loss")
        cursor += b
        step += 1
        updates += 1
        metrics["loss_sum"] += value
        metrics["tokens"] += b
        sched.step()
        metrics["k_hist"][k - 1] += 1
        metrics["k_tokens"][k - 1] += b
        metrics["step_flops"] = b * costs[k - 1]
        metrics["train_flops"] += metrics["step_flops"]
        metrics["step_k"] = k
        if updates <= warmup:
            tick = time.monotonic()
            continue
        measured += b
        elapsed = time.monotonic() - tick
        rate = measured / elapsed
        if a.benchmark:
            if updates == warmup + a.benchmark:
                peaks = torch.tensor(
                    [
                        torch.cuda.max_memory_allocated() if gpu else 0,
                        torch.cuda.max_memory_reserved() if gpu else 0,
                    ],
                    device=device,
                )
                if world > 1:
                    dist.all_reduce(peaks, op=dist.ReduceOp.MAX)
                result = {
                    "updates": a.benchmark,
                    "warmup": warmup,
                    "seconds": elapsed,
                    "tokens_per_sec": rate,
                    "section_hours": (hi - lo) / rate / 3600,
                    "hours_200m": 2e8 / rate / 3600,
                    "hours_1b": 1e9 / rate / 3600,
                    "hours_2b": 2e9 / rate / 3600,
                    "hours_3b": 3e9 / rate / 3600,
                    "peak_allocated_mib": peaks[0].item() / 2**20,
                    "peak_reserved_mib": peaks[1].item() / 2**20,
                    "world": world,
                }
                report(result)
                return result
            continue
        stop = cursor == hi or updates == a.max_updates
        if a.minutes:
            deadline = torch.tensor(
                int(time.monotonic() - start >= a.minutes * 60), device=device
            )
            if world > 1:
                dist.all_reduce(deadline, op=dist.ReduceOp.MAX)
            stop = stop or bool(deadline.item())
        echo = stop or updates % 25 == 1 or step % a.save_every == 0
        if echo or plan is not None:
            report(
                {
                    "section": a.section,
                    "branch": a.branch,
                    "step": step,
                    "cursor": cursor,
                    "tokens": metrics["tokens"],
                    "k": k,
                    "k_hist": metrics["k_hist"],
                    "k_tokens": metrics["k_tokens"],
                    "step_flops": metrics["step_flops"],
                    "train_flops": metrics["train_flops"],
                    "ce": value / b,
                    "lr_next": sched.get_last_lr()[0],
                    "tokens_per_sec": rate,
                    "complete": cursor == hi,
                },
                echo=echo,
            )
        if stop or step % a.save_every == 0:
            save()
        if stop:
            return metrics


if __name__ == "__main__":
    try:
        run(parse())
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
