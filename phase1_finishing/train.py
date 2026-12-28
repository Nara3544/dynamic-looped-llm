"""torchrun --standalone --nproc_per_node=2 -m phase1_finishing.train"""

import contextlib, json, math, os, time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from tokenizers import Tokenizer
from phase1_finishing.branch import (
    G,
    T,
    N,
    STEPS,
    RUN,
    ISO,
    PEAK,
    draw,
    cost,
    build,
    verify_budget,
    expand,
)
from phase1_finishing.prepare import BASE, NEW, OLD, VAL, sha


def autocast():
    return torch.autocast("cuda", dtype=torch.float16)


def sequences(data, indices, width=T):
    z = torch.as_tensor(
        np.stack([data[i : i + width + 1] for i in indices]).astype(np.int64),
        device="cuda",
    )
    return z[:, :-1], z[:, 1:]


@torch.no_grad()
def evaluate(model, val, generate=False):
    model.eval()
    orig = model.loops
    depth = model.depth
    if len(depth) == 2:
        expand(model)  # reference extrapolation only, restore optimizer parameter below
    result = {}
    for k in range(1, 5):
        model.loops = k
        stats = {}
        for name, data in val.items():
            n, tail = divmod(len(data) - 1, T)
            total = 0.0
            for i in range(0, n, 4):
                starts = np.arange(i, min(n, i + 4)) * T
                with autocast():
                    ce = model(*sequences(data, starts))
                total += ce.item() * len(starts) * T
                if i == 12:
                    legacy = total / (16 * T)
            if tail:
                with autocast():
                    total += model(*sequences(data, [n * T], tail)).item() * tail
            mean = total / (len(data) - 1)
            stats[name] = dict(
                ce=mean,
                ppl=math.exp(mean),
                n=len(data) - 1,
                legacy_ce=legacy,
                legacy_ppl=math.exp(legacy),
            )
        if generate:
            tok = Tokenizer.from_file(str(NEW / "tokenizer.json"))
            ids = tok.encode("What is truth?").ids
            for _ in range(48):
                ids.append(
                    model(torch.tensor([ids], device="cuda"))[0, -1].argmax().item()
                )
                if ids[-1] == 0:
                    break
            stats["sample"] = tok.decode(ids)
        result[str(k)] = stats
    model.depth = depth
    model.loops = orig
    model.train()
    return result


def batches(data, order, i, rank):
    start = (i - 1) * (G // T)
    end = min(start + G // T, len(order))
    for j in range(start + rank * 4, end, 8):
        yield sequences(data, order[j : j + 4] * T), 4 * T
    if i == STEPS:
        yield sequences(data, [N - 256 + 128 * rank], 128), 128


def lr(i):
    warm = math.ceil(0.02 * STEPS)
    if i <= warm:
        return PEAK * i / warm
    return PEAK * 0.5 * (1 + math.cos(math.pi * (i - warm - 1) / (STEPS - warm)))


def log(*args):
    print(*args, flush=True)


def branch_run(branch, rank, meta, data, val, order):
    out = Path("runs") / RUN[branch]
    if rank == 0:
        out.mkdir()
    dist.barrier()
    torch.manual_seed(42)
    state = torch.load(BASE, map_location="cpu", weights_only=False)
    sig = state["signature"]
    assert state["step"] == 6104 and state["tokens_seen"] == 6104 * G
    assert (
        sig["seed"],
        sig["world"],
        sig["seq"],
        sig["global_batch"],
        sig["micro"],
    ) == (42, 2, T, G, 4)
    assert sig["data"] == json.loads((OLD / "manifest.json").read_text())
    assert (
        sig["config"]["variant"] == "B2"
        and sig["config"]["use_input_injection"]
        and sig["config"]["use_depth_emb"]
    )
    assert abs(state["model"]["gate"].item() + 0.15704458951950073) < 1e-7
    model, opt = build(state, branch, "cuda")
    scaler = torch.amp.GradScaler("cuda")
    scaler.load_state_dict(state["scaler"])
    del state
    result = {"run": RUN[branch]}
    if branch == "A" and not rank:
        log("Evaluating common parent")
        result["parent"] = evaluate(model, val)
        for s, ref in zip(
            ["general", "modern_phil", "classic_phil"],
            [4.2058762, 3.7527251, 4.2149091],
        ):
            assert abs(result["parent"]["2"][s]["legacy_ce"] - ref) < 0.0001, result[
                "parent"
            ]["2"]
        log("V5 scores reproduced", result["parent"]["2"])
    dist.barrier()
    net = DDP(model, device_ids=[rank], broadcast_buffers=False)
    plan = torch.tensor([draw(branch, i) for i in range(1, STEPS + 1)], device="cuda")
    check = plan.clone()
    dist.broadcast(check, src=0)
    assert torch.equal(plan, check)
    schedule = plan.tolist()
    gpu = 0.0
    skips = []
    bads = []
    flops = seen = 0
    hist = Counter()
    torch.cuda.reset_peak_memory_stats()
    dist.barrier()
    start = time.perf_counter()
    train_sec = 0.0
    for i, k in enumerate(schedule, 1):
        tick = time.perf_counter()
        model.loops = k
        hist[k] += 1
        count = min(G, N - seen)
        opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:
            group["lr"] = lr(i)
        loss = torch.zeros((), device="cuda")
        used = 0
        for (x, y), nt in batches(data, order, i, rank):
            used += nt
            with net.no_sync() if 2 * used < count else contextlib.nullcontext():
                with autocast():
                    part = net(x, y) * (2 * nt / count)
                scaler.scale(part).backward()
            loss += part.detach()
            flops += cost(k, x.size(1)) * 2 * nt
        assert 2 * used == count
        seen += count
        scaler.unscale_(opt)
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        dist.all_reduce(loss)
        loss /= 2
        flag = torch.stack(
            [
                ~torch.isfinite(loss),
                ~torch.isfinite(grad),
                torch.isnan(loss) | torch.isnan(grad),
            ]
        ).int()
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        bad_loss, bad_grad, nan = flag.tolist()
        scale = scaler.get_scale()
        if bad_loss or bad_grad:
            bads.append([i, bad_loss, bad_grad, nan])
            scaler.update(new_scale=scale * 0.5)
        else:
            scaler.step(opt)
            scaler.update()
        if bad_loss or bad_grad or scaler.get_scale() < scale:
            skips.append(i)
        torch.cuda.synchronize()
        train_sec += time.perf_counter() - tick
        point = "iso" if i == ISO[branch] else "final" if i == STEPS else None
        if not rank:
            record = dict(
                step=i,
                k=k,
                loss=loss.item() if not bad_loss else None,
                grad=grad.item() if not bad_grad else None,
                lr=lr(i),
                tokens=seen,
                flops=flops,
                train_seconds=train_sec,
                skips=len(skips),
            )
            with (out / "metrics.jsonl").open("a") as f:
                print(json.dumps(record, allow_nan=False), file=f)
            if i % 50 == 0 or point or i == 1:
                log(
                    "STEP",
                    branch,
                    i,
                    "tokens",
                    seen,
                    "s",
                    round(train_sec),
                    "tps",
                    round(seen / train_sec),
                    "skips",
                    len(skips),
                    "K",
                    k,
                )
        if point or i % 500 == 0:
            peak = torch.tensor(
                torch.cuda.max_memory_allocated() / 2**30, device="cuda"
            )
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
            gpu = max(gpu, peak.item())
            if point == "iso":
                assert flops == verify_budget()
            if not rank:
                info = dict(
                    step=i,
                    tokens=seen,
                    flops=flops,
                    train_seconds=train_sec,
                    tps=seen / train_sec,
                    gpu_hours=train_sec / 1800,
                    peak_allocated_gib=gpu,
                    skips=skips.copy(),
                    nonfinite=bads.copy(),
                    nan_steps=[v[0] for v in bads if v[-1]],
                    skip_rate=len(skips) / i,
                    k_counts=dict(hist),
                    gate=model.gate.item(),
                )
                temp = out / "latest.tmp"
                torch.save(
                    dict(
                        model=model.state_dict(),
                        optimizer=opt.state_dict(),
                        scaler=scaler.state_dict(),
                        signature=dict(
                            config=sig["config"],
                            depth_rows=len(model.depth),
                            branch=branch,
                            seed=42,
                            seq=T,
                            global_batch=G,
                            world=2,
                            peak=PEAK,
                            manifest_sha=sha(NEW / "manifest.json"),
                            base_sha=meta["parent_sha"],
                        ),
                        step=6104 + i,
                        tokens_seen=6104 * G + seen,
                        info=info,
                    ),
                    temp,
                )
                temp.replace(out / "latest.pt")
                if point == "iso":
                    (out / "iso.pt").hardlink_to(out / "latest.pt")
                if point:
                    info["val"] = evaluate(model, val, point == "final")
                    info["wall_seconds"] = time.perf_counter() - start
                    result[point] = info
                    (out / "summary.json").write_text(
                        json.dumps(result, allow_nan=False, indent=2)
                    )
                    log("SAVED", branch, point)
            dist.barrier()
            torch.cuda.reset_peak_memory_stats()
    assert seen == N
    return result


def main():
    rank = int(os.environ["LOCAL_RANK"])
    assert torch.cuda.device_count() == 2 and "T4" in torch.cuda.get_device_name(rank)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    assert dist.get_world_size() == 2
    verify_budget()
    meta = json.loads((NEW / "manifest.json").read_text())
    assert sha(BASE) == meta["parent_sha"]
    assert all(sha(NEW / k) == v for k, v in meta["files"].items())
    val = {f[4:-4]: np.memmap(NEW / f, mode="r", dtype="<u2") for f in VAL}
    data = np.memmap(NEW / "train.bin", mode="r", dtype="<u2")
    order = np.random.default_rng(42).permutation(N // T)
    result = {
        "data": {k: v for k, v in meta.items() if k != "groups"},
        "peak_lr": PEAK,
        "seed": 42,
        "gpu": [torch.cuda.get_device_name(i) for i in range(2)],
        "torch": str(torch.__version__),
    }
    for b in RUN:
        result[b] = branch_run(b, rank, meta, data, val, order)
        if not rank:
            assert sha(BASE) == meta["parent_sha"]
            Path("phase1_finishing/results.json").write_text(
                json.dumps(result, allow_nan=False, indent=2)
            )
        dist.barrier()
    if not rank:
        log("DONE300")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
