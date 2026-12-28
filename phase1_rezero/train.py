"""V6 branch B training loop, with ReZero, preflight checks and C-only writes."""

import contextlib, json, os, time, hashlib
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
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
    verify_budget,
)
from phase1_finishing.train import batches, lr, log, autocast, sequences
from phase1_finishing.prepare import BASE, NEW, OLD, VAL, sha
from phase1_rezero.model import RUN as C, build, initial_check

ROOT = Path("phase1_rezero")
V6 = Path("phase1_finishing/results.json")


def records(b):
    return [
        json.loads(line)
        for line in (Path("runs") / b / "metrics.jsonl").read_text().splitlines()
    ]


def verify_plan(rows):
    assert len(rows) == STEPS
    for i, r in enumerate(rows, 1):
        assert (r["step"], r["k"], r["lr"], r["tokens"]) == (
            i,
            draw("B", i),
            lr(i),
            min(i * G, N),
        )


def train(rank, meta, data, order):
    branch = "C"
    out = Path("runs") / C
    assert not out.exists()
    dist.barrier()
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

    model, opt, ref = build(state, "cuda")
    scaler = torch.amp.GradScaler("cuda")
    scaler.load_state_dict(state["scaler"])
    ids, _ = sequences(data, [0, 512])
    with autocast():
        check0 = initial_check(model, ref, ids)
    del ref, state
    result = dict(run=C, initial=check0)
    log("INITIAL", rank, check0)
    dist.barrier()
    net = DDP(model, device_ids=[rank], broadcast_buffers=False)
    plan = torch.tensor([draw("B", i) for i in range(1, STEPS + 1)], device="cuda")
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
        point = "iso" if i == ISO["B"] else "final" if i == STEPS else None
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
                alpha=model.alpha.tolist(),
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
                    "alpha",
                    model.alpha.tolist(),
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
                    k_counts={str(k): v for k, v in hist.items()},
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
                    info["alpha"] = model.alpha.tolist()
                    info["wall_seconds"] = time.perf_counter() - start
                    result[point] = info
                    (out / "summary.json").write_text(
                        json.dumps(result, allow_nan=False, indent=2)
                    )
                    log("SAVED", branch, point, info["alpha"])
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

    assert sha(V6) == "01a77aa2fbc063537686b2b92e2e3891e816c55c1341e43f2e75dd241db26cb1"
    prior = json.loads(V6.read_text())
    assert prior["data"] == {k: v for k, v in meta.items() if k != "groups"}
    b = records(RUN["B"])
    verify_plan(b)
    data = np.memmap(NEW / "train.bin", mode="r", dtype="<u2")
    assert len(data) == N + 1
    order = np.random.default_rng(42).permutation(N // T)
    result = train(rank, meta, data, order)
    if rank == 0:
        finalize(result, b, meta, order, prior)
    dist.barrier()
    dist.destroy_process_group()


def finalize(result, b, meta, order, prior):
    c = records(C)
    verify_plan(c)
    assert all(i["flops"] == j["flops"] for i, j in zip(b, c))
    assert sha(BASE) == meta["parent_sha"]
    for tag in ["iso", "final"]:
        for key in ("step", "tokens", "k_counts", "flops"):
            assert result[tag][key] == prior["B"][tag][key]
    result.update(
        seed=42,
        peak_lr=PEAK,
        torch=str(torch.__version__),
        gpu=[torch.cuda.get_device_name(i) for i in range(2)],
        data=prior["data"],
        matched_B_steps=len(c),
        order_sha=hashlib.sha256(order.astype("<i8").tobytes()).hexdigest(),
        k_sha=hashlib.sha256(bytes(r["k"] for r in c)).hexdigest(),
    )
    (ROOT / "training.json").write_text(
        json.dumps(result, allow_nan=False, indent=2)
    )
    log("TRAIN_DONE8")


if __name__ == "__main__":
    main()
