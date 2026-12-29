"""Joint quality and B=1 autoregressive benchmark. No teacher-forced speed proxy."""

import argparse
import copy
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from distill_gate_100m import GROUPS, LIMIT, ce
from dynamic_100m import BudgetFeedback, DynamicKV, route, routed
from dynamic_components_100m import arm_names, compare_components, entropy_reference
from dynamic_data_100m import (
    BUDGETS,
    batches,
    load_policy,
    model_and_data,
    precision,
    slots,
    write_json,
)
from dynamic_graph_100m import StaticDecode
from dynamic_quality_100m import evaluate
from infer_100m import windows_memory
from train_section import sha


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.inference_mode()
def run_decode(model, prompt, steps, *, plan=None, **policy):
    """Return greedy IDs and measured data. No host reads inside the loop except routing."""
    if steps < 1 or prompt.ndim != 2 or prompt.size(0) != 1 or prompt.size(1) < 1:
        raise ValueError("Need a nonempty single prompt and positive steps")
    device = prompt.device
    ctx = prompt.size(1)
    synchronize(device)
    if prompt.is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    begin = time.perf_counter()
    decoder = DynamicKV(model, ctx + steps, **policy)
    decoder.begin_window(ctx)
    logits, prompt_depths = decoder.push(prompt, last_only=True)
    x = logits.argmax(-1)
    if plan is not None:
        plan.reset(decoder, x)
    synchronize(device)
    start = time.perf_counter()
    decoder.begin_window(steps)
    ids, depths = [], []
    if plan is None:
        for _ in range(steps):
            logits, d = decoder.push(x, last_only=True)
            x = logits.argmax(-1)
            ids.append(x)
            depths.append(d)
    else:
        for _ in range(steps):
            _, d = plan.advance(decoder)
            depths.append(d)
    synchronize(device)
    end = time.perf_counter()
    if plan is None:
        tokens = torch.cat(ids, 1).cpu()
        trace = torch.cat(depths, 1).cpu()
    else:
        tokens = plan.tokens[:, ctx : ctx + steps].to("cpu", copy=True)
        trace = torch.tensor([depths], dtype=torch.long)
    if decoder.remaining not in (None, 0) or decoder.pos != ctx + steps:
        raise RuntimeError("Incorrect cache length or unspent decode budget")
    row = {
        "ctx": ctx,
        "batch": 1,
        "steps": steps,
        "prefill_seconds": start - begin,
        "decode_seconds": end - start,
        "tokens_per_sec": steps / (end - start),
        "input_inclusive_tokens_per_sec": (steps + 1) / (end - begin),
        "prompt_mean_k": float(prompt_depths.float().mean()),
        "mean_k": float(trace.float().mean()),
        "tokens_sha256": hashlib.sha256(tokens.numpy().tobytes()).hexdigest(),
        "depths_sha256": hashlib.sha256(trace.numpy().tobytes()).hexdigest(),
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20
        if prompt.is_cuda
        else None,
        "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20
        if prompt.is_cuda
        else None,
    }
    return tokens, trace, row


def aggregate(rows, seed):
    """Ratio of total throughputs. Pair on prompt and repeat before resampling."""
    totals = {}
    ordered = sorted({(r["prompt"], r["repeat"]) for r in rows})
    for key in ("fixed2", *BUDGETS):
        group = {(r["prompt"], r["repeat"]): r for r in rows if r["policy"] == key}
        if (
            set(group) != set(ordered)
            or not group
            or len(group) != sum(r["policy"] == key for r in rows)
        ):
            raise ValueError("Incomplete paired timing table")
        timings = [group[ix] for ix in ordered]
        elapsed = np.asarray([r["decode_seconds"] for r in timings])
        prefill = np.asarray([r["prefill_seconds"] for r in timings])
        counts = np.asarray([r["steps"] for r in timings])
        if key == "fixed2":
            baseline = elapsed
            base_total = elapsed + prefill
            base_counts = counts
        if not np.array_equal(counts, base_counts) or not (elapsed > 0).all():
            raise ValueError("Mismatched generated token counts or invalid duration")
        ratio = baseline.sum() / elapsed.sum()
        bounds = None
        if len(group) > 1:
            ix = np.random.default_rng(seed).integers(
                len(group), size=(2000, len(group))
            )
            sample = baseline[ix].sum(1) / elapsed[ix].sum(1)
            bounds = np.quantile(sample, [0.025, 0.975]).tolist()
        full = elapsed + prefill
        totals[key] = {
            "runs": len(group),
            "tokens_per_sec": float(counts.sum() / elapsed.sum()),
            "prefill_ms_median": float(np.median(prefill) * 1000),
            "run_mean_ms_per_token_p50": float(np.median(1000 * elapsed / counts)),
            "run_mean_ms_per_token_p95": float(
                np.quantile(1000 * elapsed / counts, 0.95)
            ),
            "mean_k": float(np.average([r["mean_k"] for r in timings], weights=counts)),
            "speedup_vs_k2": float(ratio),
            "speedup_ci95": bounds,
            "inclusive_speedup_vs_k2": float(base_total.sum() / full.sum()),
            "input_inclusive_tokens_per_sec": float((counts + 1).sum() / full.sum()),
        }
    return totals


def benchmark(
    model,
    parts,
    halt,
    gate,
    calibration,
    *,
    contexts=(128, 512),
    steps=128,
    prompts=3,
    repeats=4,
    seed=42,
    cuda_graphs=False,
    fraction=1.0,
):
    if (
        min(steps, prompts, repeats) < 1
        or not contexts
        or min(contexts) < 1
        or len(set(contexts)) != len(contexts)
    ):
        raise ValueError("Need distinct positive contexts, steps, prompts and repeats")
    policies = {"fixed2": {"k": 2}}
    if cuda_graphs and fraction != 1.0:
        raise ValueError("Final KV mixing is available on the eager cache only")
    for key in BUDGETS:
        policies[key] = {
            "halt": halt,
            "gate": gate,
            "target_k": float(key),
            "threshold": calibration["thresholds"][key],
            "feedback": BudgetFeedback.from_calibration(calibration),
            "fraction": fraction,
        }
    dev = model.freq.device
    names = list(policies)
    results = {}
    for ctx in contexts:
        runs = []
        setup_seconds = 0.0
        plan = None
        if cuda_graphs:
            synchronize(dev)
            start = time.perf_counter()
            plan = StaticDecode(model, halt, gate, ctx + steps, capture=True)
            synchronize(dev)
            setup_seconds = time.perf_counter() - start
        for j in range(prompts):
            domain = list(GROUPS)[j % len(GROUPS)]
            source = parts[domain][1:]
            offset = (j // len(GROUPS)) * ctx
            if offset + ctx > len(source):
                raise ValueError("Insufficient real validation prompt tokens")
            prompt = torch.tensor(
                source[offset : offset + ctx].astype("int64"), device=dev
            )[None]
            if j == 0:
                for params in policies.values():
                    run_decode(model, prompt, min(16, steps), plan=plan, **params)
            for r in range(repeats):
                rotation = (j + r // 2) % len(names)
                order = names[rotation:] + names[:rotation]
                if r % 2:
                    order = order[::-1]
                for name in order:
                    _, _, row = run_decode(
                        model, prompt, steps, plan=plan, **policies[name]
                    )
                    runs.append(
                        dict(policy=name, prompt=j, group=domain, repeat=r, **row)
                    )
        summary = aggregate(runs, seed)
        results[str(ctx)] = {
            "policies": summary,
            "runs": runs,
            "engine": "cuda_graphs" if cuda_graphs else "eager",
            "graph_setup_seconds": setup_seconds,
            "windows_shared_snapshot_mib": windows_memory()
            if dev.type == "cuda"
            else None,
        }
        print(
            "B=1",
            ctx,
            {k: round(v["speedup_vs_k2"], 4) for k, v in summary.items()},
            flush=True,
        )
    return results


@torch.inference_mode()
def audit(model, stream, halt, gate, calibration, length=64, *, fraction=1.0):
    """CPU FP32 inspection of the actual policy, including split prefill and suffix edits."""
    n = min(length, len(stream) - 1)
    if n < 2:
        raise ValueError("Need at least two predictions for the audit")
    if model.freq.device.type != "cpu":
        model, halt, gate = (
            copy.deepcopy(m).cpu().float() for m in (model, halt, gate)
        )
    x, y = next(batches(stream[: n + 1], 1, "cpu", n))
    changed = x.clone()
    split = n // 2
    changed[:, split:] = (changed[:, split:] + 1) % model.config.vocab_size
    first, other = model.first_pass(x), model.first_pass(changed)
    scores, altered = gate(*first[:2]), gate(*other[:2])
    if not torch.equal(scores[:, :split], altered[:, :split]):
        raise RuntimeError("Future leak into gate scores")
    report = {}
    for key in BUDGETS:
        th = calibration["thresholds"][key]
        target = float(key)
        count = round((target - 1) * n)
        feedback = BudgetFeedback.from_calibration(calibration)
        mask = route(scores, th, count, feedback)
        altered_mask = route(altered, th, count, feedback)
        ref = routed(model, first, halt, mask, fraction=fraction)
        alt = routed(model, other, halt, altered_mask, fraction=fraction)
        if not torch.equal(ref[:, :split], alt[:, :split]) or not torch.equal(
            mask[:, :split], altered_mask[:, :split]
        ):
            raise RuntimeError("Future leak into prefix")
        stats = []
        for chunk in sorted({1, min(7, n), n}):
            decoder = DynamicKV(
                model,
                n,
                halt=halt,
                gate=gate,
                threshold=th,
                target_k=target,
                feedback=feedback,
                fraction=fraction,
            )
            logits, depths = zip(*(decoder.push(part) for part in x.split(chunk, 1)))
            values = torch.cat(logits, 1)
            err = abs(float(ce(values, y).double().mean() - ce(ref, y).double().mean()))
            if (
                not torch.equal(torch.cat(depths, 1), 1 + mask.long())
                or not err <= 1e-5
            ):
                raise RuntimeError(
                    f"FP32 cache mismatch at {key}, chunk {chunk}: {err}"
                )
            stats.append(
                {
                    "chunk": chunk,
                    "absolute_ce_error": err,
                    "max_logit_error": float((values - ref).abs().max()),
                    "greedy_changes": int((values.argmax(-1) != ref.argmax(-1)).sum()),
                }
            )
        report[key] = {
            "prefix": split,
            "score_changes": 0,
            "depth_changes": 0,
            "logit_changes": 0,
            "checks": stats,
            "tokens": n,
        }
    return report


@torch.inference_mode()
def sequential_sample(
    model,
    stream,
    halt,
    gate,
    calibration,
    length=512,
    *,
    plan=None,
    fraction=1.0,
    slot_fn=slots,
):
    """Replay a real window at the deployed dtype. Separate routing drift from KV error."""
    n = min(length, len(stream) - 1)
    x, y = next(batches(stream[: n + 1], 1, model.freq.device, n))
    first = model.first_pass(x)
    scores = gate(*first[:2])
    feedback = BudgetFeedback.from_calibration(calibration)
    result = {}
    for key in ("fixed2", *BUDGETS):
        if key == "fixed2":
            engine = DynamicKV(model, n)
            votes = torch.ones_like(x, dtype=torch.bool)
            reference = model(x, k=2)
        else:
            cut = calibration["thresholds"][key]
            count = slot_fn(key, n)
            votes = route(scores, cut, count, feedback)
            reference = routed(model, first, halt, votes, fraction=fraction)
            engine = DynamicKV(
                model,
                n,
                halt=halt,
                gate=gate,
                threshold=cut,
                target_k=1 + count / n,
                feedback=feedback,
                fraction=fraction,
            )
        if plan is None:
            logits, depths = zip(*(engine.push(token) for token in x.split(1, 1)))
            actual = torch.cat(logits, 1)
            active = torch.cat(depths, 1) == 2
        else:
            plan.reset(engine, x[:, :1])
            logits, depths = [], []
            for token in x.split(1, 1):
                plan.token.copy_(token)
                output, depth = plan.advance(engine)
                # CUDA graph replay reuses the same logit storage.
                logits.append(output.clone())
                depths.append(depth)
            actual = torch.cat(logits, 1)
            active = torch.tensor([depths], device=x.device) == 2
        if active.sum() != votes.sum() or not torch.isfinite(actual).all():
            raise RuntimeError("Invalid on-device replay")
        changes = int((active != votes).sum())
        matched = (
            routed(model, first, halt, active, fraction=fraction)
            if changes
            else reference
        )

        def avg(z):
            return ce(z, y).cpu().double().mean().item()

        loss = avg(actual)
        result[key] = {
            "tokens": n,
            "deep": int(active.sum()),
            "sequential_ce": loss,
            "dense_ce": avg(reference),
            "matched_absolute_ce_error": abs(loss - avg(matched)),
            "depth_changes": changes,
            "greedy_changes": int((actual.argmax(-1) != reference.argmax(-1)).sum()),
        }
    return result


def replay_corpus(
    model,
    stream,
    halt,
    gate,
    calibration,
    length,
    *,
    plan=None,
    fraction=1.0,
    slot_fn=slots,
    progress=None,
):
    """Replay every real token at B=1, retaining the exact tail and no prefills.

    The dense comparison here is also B=1. The separate quality report uses
    batched reference passes. Its routing may differ slightly at lower precision.
    """
    if length < 1 or len(stream) < 2:
        raise ValueError("Need a positive context and at least one prediction")
    rows = []
    for start in range(0, len(stream) - 1, length):
        section = stream[start : start + length + 1]
        record = sequential_sample(
            model,
            section,
            halt,
            gate,
            calibration,
            length,
            plan=plan,
            fraction=fraction,
            slot_fn=slot_fn,
        )
        rows.append(record)
        if progress is not None:
            progress(len(rows), record)
    return {"rows": rows, "summary": replay_summary(rows, len(stream) - 1)}


def replay_summary(rows, predictions):
    """Count weights include the shorter final window. Never average window means."""
    if not rows or predictions < 1:
        raise ValueError("Need replay rows and positive prediction count")
    result = {}
    for key in ("fixed2", *BUDGETS):
        records = [r[key] for r in rows]
        if sum(r["tokens"] for r in records) != predictions:
            raise ValueError("Incomplete replay")
        ce_stats = {
            name: sum(r[name] * r["tokens"] for r in records) / predictions
            for name in ("sequential_ce", "dense_ce")
        }
        deep = sum(r["deep"] for r in records)
        result[key] = {
            **ce_stats,
            "tokens": predictions,
            "deep": deep,
            "mean_k": 1 + deep / predictions,
            "minus_dense": ce_stats["sequential_ce"] - ce_stats["dense_ce"],
            "max_window_matched_ce_error": max(
                r["matched_absolute_ce_error"] for r in records
            ),
            "depth_changes": sum(r["depth_changes"] for r in records),
            "greedy_changes": sum(r["greedy_changes"] for r in records),
        }
        result[key]["minus_fixed2"] = (
            ce_stats["sequential_ce"] - result["fixed2"]["sequential_ce"]
        )
    return result


def compare_replay(summary, group):
    """Use measured sequential K2 and dynamic CE with the same dense controls."""
    for key in BUDGETS:
        stats = summary[key]
        baseline = group["rows"][key]
        if stats["tokens"] != group["tokens"] or stats["deep"] != baseline["deep"]:
            raise ValueError("Full replay and dense evaluation budgets differ")
        p = stats["deep"] / stats["tokens"]
        fixed2 = summary["fixed2"]["sequential_ce"]
        public2 = (
            fixed2 if group["final_kv_fraction"] == 1.0 else group["adapted_k2_ce"]
        )
        controls = {
            "L12": (1 - p) * group["k1_ce"] + p * fixed2,
            "adapted_L12": (1 - p) * group["adapted_k1_ce"] + p * public2,
            "position": baseline["position_ce"],
            "shuffle": baseline["shuffle_ce"],
        }
        loss = stats["sequential_ce"]
        stats["minus_batched_ce"] = loss - baseline["ce"]
        stats["minus_controls"] = {k: loss - v for k, v in controls.items()}
        stats["quality_pass"] = stats["minus_fixed2"] <= LIMIT and all(
            delta < 0 for delta in stats["minus_controls"].values()
        )
    return summary


def verdict(groups, speed, hardware, full_replay=None):
    """A CPU or MPS run cannot certify a GeForce RTX target."""
    result = {}
    for key in BUDGETS:
        dense = all(groups[g]["rows"][key]["quality_pass"] for g in GROUPS)
        sequential = (
            all(full_replay[g][key]["quality_pass"] for g in GROUPS)
            if full_replay is not None
            else None
        )
        quality = dense and sequential is not False
        fast = all(
            ctx in speed and speed[ctx]["policies"][key]["speedup_vs_k2"] >= 1.10
            for ctx in ("128", "512")
        )
        result[key] = {
            "dense_quality_pass": dense,
            "full_replay_quality_pass": sequential,
            "quality_pass": quality,
            "measured_speed_pass": fast,
            "rtx4060ti_pass": bool(quality and fast and hardware),
        }
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--expect-tokens", type=int, help="Check a complete fixed snapshot")
    p.add_argument("--policy", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    p.add_argument("--ctx", type=int, nargs="+", default=[128, 512])
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--prompts", type=int, default=3)
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--quality-only", action="store_true")
    p.add_argument(
        "--components",
        action="store_true",
        help="Paired ablations of the learned exit, memory, budget and final KV",
    )
    p.add_argument(
        "--legacy-gate",
        type=Path,
        help="Add an optional distill_gate_100m entropy gate to --components",
    )
    p.add_argument(
        "--full-replay",
        action="store_true",
        help="Also score every position at B=1 for fixed2 and all budgets. Slow.",
    )
    p.add_argument(
        "--final-kv-fraction",
        type=float,
        default=1.0,
        help="Public final KV deep fraction. Keep self KV deep; fixed2 stays original",
    )
    p.add_argument(
        "--cuda-graphs",
        action="store_true",
        help="Optional static-cache CUDA graphs for both policies",
    )
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)
    if a.cuda_graphs and a.device != "cuda":
        p.error("--cuda-graphs requires --device cuda")
    fraction = a.final_kv_fraction
    if not 0 <= fraction <= 1 or (a.cuda_graphs and fraction != 1.0):
        p.error("Use a fraction in [0,1]. CUDA Graphs requires 1")
    if a.legacy_gate and not a.components:
        p.error("--legacy-gate requires --components")
    if a.components and fraction != 1.0:
        p.error(
            "--components measures final-KV variants against the default fraction 1"
        )
    if a.out.exists():
        p.error("Choose a new output directory")
    if (
        min(a.steps, a.batch, a.prompts, a.repeats, *a.ctx) < 1
        or a.bootstrap < 0
        or a.bootstrap == 1
    ):
        p.error("Invalid benchmark sizes")
    policy_hash = sha(a.policy)
    info = torch.load(a.policy, weights_only=True, map_location="cpu")["fit"]
    model, parts, meta = model_and_data(
        a.checkpoint,
        a.data,
        a.device,
        info["exit_windows"],
        info["gate_windows"],
        info["cal_windows"],
        a.expect_tokens if a.expect_tokens is not None else info.get("expect_tokens"),
    )
    halt, gate, cal, fit = load_policy(a.policy, model, meta)
    target_dtype = torch.bfloat16 if model.freq.is_cuda else model.embed.weight.dtype
    if fit["dtype"] != str(target_dtype):
        p.error("Use a policy calibrated in the execution dtype")
    if fraction != 1.0 and halt.last is not None:
        p.error("Final KV mixing needs a shared final block")
    if a.components and halt.last is not None:
        p.error("--components requires a shared final block")
    checks = audit(model, parts["general"], halt, gate, cal, fraction=fraction)
    model, halt = precision(model, halt)
    hardware = (
        torch.cuda.get_device_name(model.freq.device)
        if model.freq.is_cuda
        else platform.machine()
    )
    result = {
        **meta,
        "verified_tokens": a.expect_tokens
        if a.expect_tokens is not None
        else info.get("expect_tokens"),
        "policy_sha256": policy_hash,
        "device": a.device,
        "hardware": hardware,
        "torch": str(torch.__version__),
        "dtype": str(model.embed.weight.dtype),
        "seed": a.seed,
        "audit": checks,
        "final_kv_fraction": fraction,
        "engine": "cuda_graphs" if a.cuda_graphs else "eager",
        "sequential_sample": {},
        "groups": {},
    }
    legacy = None
    if a.components:
        reference_hash = sha(a.legacy_gate) if a.legacy_gate else None
        if a.legacy_gate:
            legacy = entropy_reference(model, a.legacy_gate, meta["checkpoint_sha256"])
        result["components"] = {
            "columns": ["tokens", *arm_names(fit["teacher"], legacy is not None)],
            "legacy_sha256": reference_hash,
            "groups": {},
        }
    a.out.mkdir(parents=True, exist_ok=False)
    plan = (
        StaticDecode(model, halt, gate, meta["seq"], capture=True)
        if a.cuda_graphs
        else None
    )
    for group in GROUPS:
        result["sequential_sample"][group] = sequential_sample(
            model,
            parts[group],
            halt,
            gate,
            cal,
            meta["seq"],
            plan=plan,
            fraction=fraction,
        )
        g = evaluate(
            model,
            parts[group],
            meta["seq"],
            a.batch,
            halt,
            gate,
            cal,
            seed=a.seed,
            repeats=a.bootstrap,
            fraction=fraction,
        )
        write_json(a.out / f"{group}_windows.json", g.pop("window_sums"))
        result["groups"][group] = g
        if a.components:
            components, windows = compare_components(
                model,
                parts[group],
                halt,
                gate,
                cal,
                meta["seq"],
                a.batch,
                legacy=legacy,
                seed=a.seed,
                draws=a.bootstrap,
                teacher=fit["teacher"],
            )
            for key in BUDGETS:
                if abs(components[key]["ce"]["all"] - g["rows"][key]["ce"]) > 1e-5:
                    raise RuntimeError("Inconsistent full policy in paired ablation")
            result["components"]["groups"][group] = components
            write_json(a.out / f"{group}_components.json", windows)
        print(
            group,
            {k: round(v["minus_fixed2"], 6) for k, v in g["rows"].items()},
            flush=True,
        )
    write_json(a.out / "quality.json", result)
    if a.full_replay:
        result["full_replay"] = {}
        for group in GROUPS:

            def report(i, _row, group=group):
                if i == 1 or i % 10 == 0:
                    print("B=1 replay", group, i, flush=True)

            replay = replay_corpus(
                model,
                parts[group],
                halt,
                gate,
                cal,
                meta["seq"],
                plan=plan,
                fraction=fraction,
                progress=report,
            )
            result["full_replay"][group] = compare_replay(
                replay["summary"], result["groups"][group]
            )
            write_json(a.out / f"{group}_replay.json", replay)
    del plan
    speed = (
        {}
        if a.quality_only
        else benchmark(
            model,
            parts,
            halt,
            gate,
            cal,
            contexts=a.ctx,
            steps=a.steps,
            prompts=a.prompts,
            repeats=a.repeats,
            seed=a.seed,
            cuda_graphs=a.cuda_graphs,
            fraction=fraction,
        )
    )
    result["speed"] = speed
    result["verdict"] = verdict(
        result["groups"],
        speed,
        model.freq.is_cuda and "4060 ti" in hardware.lower(),
        result.get("full_replay"),
    )
    if sha(a.checkpoint) != meta["checkpoint_sha256"] or sha(a.policy) != policy_hash:
        raise RuntimeError("Input file changed during benchmark")
    if a.legacy_gate and sha(a.legacy_gate) != reference_hash:
        raise RuntimeError("Legacy gate changed during scoring")
    write_json(a.out / "results.json", result)
    print(json.dumps(result["verdict"]), flush=True)
    return result


if __name__ == "__main__":
    main()
