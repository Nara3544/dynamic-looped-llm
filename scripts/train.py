import argparse
import contextlib
import json
import math
import os
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from scripts.prepare_data import SOURCES
from src.model import LAYOUT, LM, Config


def options():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=LAYOUT, default="B2")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/B2"))
    p.add_argument("--resume", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda", "mps"])
    for name, value in {
        "seq_len": 512,
        "global_batch_tokens": 32768,
        "micro_batch": 4,
        "max_steps": 0,
        "stop_after": 0,
        "eval_every": 100,
        "eval_batches": 4,
        "save_every": 100,
        "benchmark": 0,
        "seed": 42,
    }.items():
        p.add_argument("--" + name.replace("_", "-"), type=int, default=value)
    for name in ("use-qk-norm", "use-depth-emb", "use-input-injection", "tiny"):
        p.add_argument("--" + name, action="store_true")
    p.add_argument("--peak-lr", type=float, default=3e-4)
    p.add_argument("--warmup-ratio", type=float, default=0.02)
    return p.parse_args()


def random_state(device):
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state() if device == "cuda" else None,
        "mps": torch.mps.get_rng_state() if device == "mps" else None,
    }


def restore(s):
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if s["cuda"] is not None:
        torch.cuda.set_rng_state(s["cuda"])
    if s["mps"] is not None:
        torch.mps.set_rng_state(s["mps"])


def finite_json(value):
    if isinstance(value, dict):
        return {k: finite_json(v) for k, v in value.items()}
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main():
    a = options()
    world = int(os.getenv("WORLD_SIZE", "1"))
    rank = int(os.getenv("RANK", "0"))
    dev = a.device or (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    cuda = dev == "cuda"
    if cuda:
        torch.cuda.set_device(int(os.getenv("LOCAL_RANK", "0")))
    if world > 1:
        dist.init_process_group("nccl" if cuda else "gloo")
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)

    def read(name):
        return np.memmap(a.data / (name + ".bin"), mode="r", dtype="<u2")

    data = read("train")
    val = {s: read("val_" + s) for s in SOURCES}
    t, b, g = a.seq_len, a.micro_batch, a.global_batch_tokens
    if g % (world * b * t) or min(map(len, [data, *val.values()])) <= t:
        raise ValueError("Check batch divisibility and split lengths")
    accum = g // (world * b * t)
    steps = a.benchmark or a.max_steps or math.ceil(len(data) / g)
    c = Config(
        variant=a.variant,
        use_qk_norm=a.use_qk_norm,
        use_depth_emb=a.use_depth_emb,
        use_input_injection=a.use_input_injection,
        **({"d_model": 32, "d_ff": 96, "n_heads": 4} if a.tiny else {}),
    )
    model = LM(c).to(dev)
    net = (
        DDP(model, device_ids=[torch.cuda.current_device()] if cuda else None)
        if world > 1
        else model
    )
    opt = torch.optim.AdamW(
        model.parameters(), lr=a.peak_lr, betas=(0.9, 0.95), weight_decay=0.1
    )
    warm = max(1, math.ceil(a.warmup_ratio * steps))

    def schedule(i):
        if i < warm:
            return (i + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (i - warm) / max(1, steps - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    signature = {
        "config": asdict(c),
        "steps": steps,
        "global_batch": g,
        "micro": b,
        "seq": t,
        "world": world,
        "seed": a.seed,
        "device": dev,
        "lr": a.peak_lr,
        "warm": warm,
        "data": json.loads((a.data / "manifest.json").read_text()),
    }
    step = cursor = skips = 0
    elapsed = 0.0
    if a.resume:
        state = torch.load(a.resume, map_location="cpu", weights_only=False)
        if signature != state["signature"]:
            raise ValueError("Run configuration or data changed")
        for obj, key in [
            (model, "model"),
            (opt, "optimizer"),
            (sched, "scheduler"),
            (scaler, "scaler"),
        ]:
            obj.load_state_dict(state[key])
        step, cursor, skips, elapsed = (
            state[k] for k in ("step", "cursor", "skips", "elapsed")
        )
        restore(state["rng"][rank])
        del state
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    def autocast():
        return (
            torch.autocast("cuda", dtype=torch.float16)
            if cuda
            else contextlib.nullcontext()
        )

    def batch(arr, starts):
        rows = np.stack([arr[j : j + t + 1] for j in starts])
        z = torch.from_numpy(rows.astype(np.int64)).to(dev)
        return z[:, :-1], z[:, 1:]

    @torch.no_grad()
    def evaluate():
        model.eval()
        metrics = {}
        for name, arr in val.items():
            scores = []
            for start in range(0, min((len(arr) - 1) // t, b * a.eval_batches), b):
                diag = {}
                indices = np.arange(start, min(start + b, (len(arr) - 1) // t)) * t
                with autocast():
                    loss = model(*batch(arr, indices), diagnostics=diag)
                scores.extend([dict(ce=loss.item(), **diag)] * len(indices))
            means = {k: float(np.mean([r[k] for r in scores])) for k in scores[0]}
            means["ppl"] = math.exp(min(700, means["ce"]))
            metrics[name] = means
        model.train()
        return metrics

    # Deterministic permutation for each epoch of non-overlapping windows.
    n = (len(data) - 1) // t
    epoch, order = -1, None

    def offset(pos):
        nonlocal epoch, order
        e, i = divmod(pos, n)
        if epoch != e:
            order = np.random.default_rng(a.seed + e).permutation(n)
            epoch = e
        return order[i] * t

    end = min(steps, a.stop_after or steps)
    unique, loops = LAYOUT[c.variant]
    depth = (unique - 2) * loops + 2 if loops else unique
    linear = sum(p.numel() for p in model.blocks[0].parameters() if p.ndim == 2)
    flops = 6 * (linear * depth + c.vocab_size * c.d_model) + 6 * depth * t * c.d_model
    if world > 1:
        dist.barrier()
    run_start = time.perf_counter()
    for i in range(step, end):
        start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=dev)
        for j in range(accum):
            pos = cursor + (j * world + rank) * b
            x, y = batch(data, [offset(pos + k) for k in range(b)])
            sync = (
                net.no_sync()
                if world > 1 and j < accum - 1
                else contextlib.nullcontext()
            )
            with sync:
                with autocast():
                    loss = net(x, y) / accum
                scaler.scale(loss).backward()
            loss_sum += loss.detach()
        scaler.unscale_(opt)
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        lr = opt.param_groups[0]["lr"]
        if world > 1:
            dist.all_reduce(loss_sum)
            loss_sum /= world
        bad = not math.isfinite(loss_sum.item()) or not math.isfinite(grad.item())
        old = scaler.get_scale()
        if not bad:
            scaler.step(opt)
            scaler.update()
        elif cuda:
            scaler.update(new_scale=old * 0.5)
        skipped = bad or scaler.get_scale() < old
        if skipped:
            skips += 1
        else:
            sched.step()
        cursor += g // t
        step = i + 1
        if cuda:
            torch.cuda.synchronize()
        elif dev == "mps":
            torch.mps.synchronize()
        duration = time.perf_counter() - start
        peak = torch.tensor(
            torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0, device=dev
        )
        if world > 1:
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        row = {
            "step": step,
            "tokens_seen": step * g,
            "cursor": cursor,
            "lr": lr,
            "loss": loss_sum.item(),
            "grad_norm": grad.item(),
            "nonfinite": bad,
            "skip_rate": skips / step,
            "tokens_sec": g / duration,
            "peak_vram_gib": peak.item(),
            "estimated_flops": flops * step * g,
            "world": world,
        }
        if not rank:
            if not a.benchmark and (step % a.eval_every == 0 or step == end):
                row["val"] = evaluate()
            seconds = elapsed + time.perf_counter() - run_start
            row.update(
                elapsed_sec=seconds, gpu_hours=seconds * world / 3600 if cuda else 0.0
            )
            line = json.dumps(finite_json(row), allow_nan=False)
            print(line, flush=True)
            with (a.out / "metrics.jsonl").open("a") as f:
                print(line, file=f)
        if not a.benchmark and (step % a.save_every == 0 or step == end):
            states = [random_state(dev)]
            if world > 1:
                states = [None] * world
                dist.all_gather_object(states, random_state(dev))
            if not rank:
                tmp = a.out / "latest.tmp"
                torch.save(
                    {
                        "signature": signature,
                        "model": model.state_dict(),
                        "optimizer": opt.state_dict(),
                        "scheduler": sched.state_dict(),
                        "scaler": scaler.state_dict(),
                        "rng": states,
                        "step": step,
                        "tokens_seen": step * g,
                        "cursor": cursor,
                        "elapsed": seconds,
                        "skips": skips,
                    },
                    tmp,
                )
                tmp.replace(a.out / "latest.pt")
        if world > 1:
            dist.barrier()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
