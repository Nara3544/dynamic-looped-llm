"""Greedy prefix verification under a separate physical second-pass cap (§8)."""

import argparse
import json
import time
from collections import Counter

import torch
from torch.nn import functional as F

from causal_diag_100m import experiment_args, load_experiment
from infer_100m import KVDecoder, quota, windows_memory


class SpeculativeKV(KVDecoder):
    """The valid range of every cache is exactly [:pos], including after rejection."""

    @torch.inference_mode()
    def verify(self, candidates, budget, eos=None):
        """First input is known. Return logits and depths for committed inputs only."""
        if self.k != 2 or not isinstance(budget, int) or budget < 1:
            raise ValueError("Need a two-exit decoder and positive deep cap")
        if candidates.ndim != 2 or candidates.size(0) != 1 or not candidates.size(1):
            raise ValueError("Expected candidates [1,L], L >= 1")
        start = self.pos
        slots = self.window_end - start
        if slots <= 0:
            raise ValueError("KV window exhausted")
        candidates = candidates[:, :slots]
        width = candidates.size(1)
        if self.threshold is None:
            # Every candidate costs one deep slot. Reuse the contiguous K=2
            # implementation, including its causal mask and cache writes.
            v = min(width, budget)
            try:
                logits, depths = self.push(candidates[:, :v])
            finally:
                # Fixed push has no quota. Only the accepted prefix may commit.
                self.pos = start
            first = second = v
            votes = None
        else:
            logits, votes, second = self._dynamic(candidates, budget, slots)
            v = logits.size(1)
            first = width
        predictions = logits.argmax(-1)
        stop = torch.zeros_like(predictions, dtype=torch.bool)
        stop[:, :-1] = predictions[:, :-1] != candidates[:, 1:v]
        if eos is not None:
            stop |= predictions == eos
        stop[:, -1] = True
        accepted = int(stop[0].int().argmax()) + 1
        # Uncommitted rows are never read: all effective blocks overwrite the
        # entire new span before attention. Commit only after checking EOS and rejection.
        self.pos += accepted
        if votes is not None:
            committed = votes[:, :accepted]
            if self.remaining is not None:
                self.remaining = self.remaining - committed.sum()
            depths = 1 + committed.long()
        self.last_predictions = predictions[:, :accepted]
        self.last_stats = {
            "rounds": 1,
            "first": first,
            "second": second,
            "final": v,
            "limited": int(v < width),
            "rejected": v - accepted,
        }
        return logits[:, :accepted], depths[:, :accepted]

    def _dynamic(self, candidates, budget, slots):
        m, start, width = self.model, self.pos, candidates.size(1)
        end = start + width
        span = slice(start, end)
        rope = tuple(z[span] for z in self.rope)
        mask = (
            self.positions[:end] <= self.positions[span, None]
            if start and width > 1
            else None
        )
        base = self._block(m.blocks[0], 0, m.embed(candidates), rope, end, span, mask)
        h = base + m.depth[0]
        for j in range(1, 5):
            h = self._block(m.blocks[j], j, h, rope, end, span, mask)

        votes = quota(m.gate_scores(h), self.threshold, self.remaining, slots)
        # One compact index vector. The first excess vote itself is excluded.
        indices = votes[0].nonzero().flatten()
        v = int(indices[budget]) if indices.numel() > budget else width
        active = indices[:budget]
        end = start + v
        span = slice(start, end)
        h = h[:, :v]
        if active.numel() < v:
            halted = (~votes[0, :v]).nonzero().flatten()
            index = start + halted
            frozen = h[:, halted]
            frozen_rope = tuple(z[index] for z in self.rope)
            for j in range(1, 5):
                self._halt(m.blocks[j], 4 + j, frozen, frozen_rope, index)
        if active.numel():
            index = start + active
            deep = m.inject(torch.cat((h[:, active], base[:, active]), -1)) + m.depth[1]
            deep_rope = tuple(z[index] for z in self.rope)
            deep_mask = self.positions[:end] <= index[:, None]
            for j in range(1, 5):
                deep = self._block(
                    m.blocks[j], 4 + j, deep, deep_rope, end, index, deep_mask
                )
            h[:, active] = deep
        rope = tuple(z[span] for z in self.rope)
        mask = (
            self.positions[:end] <= self.positions[span, None]
            if start and v > 1
            else None
        )
        final = self._block(m.blocks[-1], -1, h, rope, end, span, mask)
        logits = F.linear(m.final(final), m.embed.weight)
        return logits, votes[:, :v], active.numel()


def copy_candidates(history, width):
    """Copy the continuation of the most recent previous occurrence of the last ID."""
    for i in range(len(history) - 2, -1, -1):
        if history[i] == history[-1]:
            return history[i : i + width]
    return history[-1:]


@torch.inference_mode()
def _decode(model, prompt, steps, policy, width, budget, eos, stats):
    if steps < 1 or not 1 <= budget <= width:
        raise ValueError("Need steps >= 1 and 1 <= deep cap <= width")
    decoder = (KVDecoder if width == 1 else SpeculativeKV)(
        model, prompt.size(1) + steps - 1, **policy
    )
    decoder.begin_window(prompt.size(1))
    logits, depths = decoder.push(prompt, last_only=True)
    token = logits.argmax(-1)
    yield token, depths[:, -1:]
    if steps == 1 or (eos is not None and token.item() == eos):
        return
    decoder.begin_window(steps - 1)
    history = prompt[0].tolist() + [token.item()] if width > 1 else None
    while decoder.pos < decoder.window_end:
        if history is None:
            logits, depths = decoder.push(token)
            token = logits.argmax(-1)
            stats.update(rounds=1, first=1, final=1)
        else:
            draft = copy_candidates(
                history, min(width, decoder.window_end - decoder.pos)
            )
            logits, depths = decoder.verify(prompt.new_tensor([draft]), budget, eos)
            stats.update(decoder.last_stats)
            token = decoder.last_predictions
            history.extend(token[0].tolist())
        yield token, depths
        if eos is not None and token[0, -1].item() == eos:
            return


@torch.inference_mode()
def generate(model, prompt, steps, *, width=8, budget=2, eos=None, **policy):
    """Same per-token interface and prompt/continuation quotas as infer.generate."""
    for ids, depths in _decode(
        model, prompt, steps, policy, width, budget, eos, Counter()
    ):
        yield from zip(ids.split(1, dim=1), depths.split(1, dim=1))


def _timed(model, prompt, steps, policy, width, cap):
    stats = Counter()
    stream = _decode(model, prompt, steps + 1, policy, width, cap, None, stats)
    cuda = prompt.is_cuda
    if cuda:
        torch.cuda.synchronize(prompt.device)
        torch.cuda.reset_peak_memory_stats(prompt.device)
    begin = time.perf_counter()
    first = next(stream)
    if cuda:
        torch.cuda.synchronize(prompt.device)
    start = time.perf_counter()
    trace = list(stream)
    if cuda:
        torch.cuda.synchronize(prompt.device)
    finish = time.perf_counter()
    seconds = finish - start
    ids, depths = (torch.cat(z, 1) for z in zip(first, *trace))
    logical = int((depths[:, 1:] - 1).sum())
    if width == 1:
        stats["second"] = logical
    row = dict(
        seconds=seconds,
        prefill_seconds=start - begin,
        end_to_end_seconds=finish - begin,
        end_to_end_tokens_per_sec=(steps + 1) / (finish - begin),
        tokens_per_sec=steps / seconds,
        steps=steps,
        mean_k=1 + logical / steps,
        physical_k=(stats["first"] + stats["second"]) / steps,
        tokens_per_round=steps / stats["rounds"],
        width=width,
        cap=cap,
        peak_allocated_mib=torch.cuda.max_memory_allocated(prompt.device) / 2**20
        if cuda
        else None,
        peak_reserved_mib=torch.cuda.max_memory_reserved(prompt.device) / 2**20
        if cuda
        else None,
        shared_snapshot_mib=windows_memory() if cuda else None,
        **{
            k: stats[k]
            for k in ("first", "second", "final", "rounds", "limited", "rejected")
        },
    )
    return row, (ids, depths)


@torch.inference_mode()
def benchmark(model, prompt, steps, threshold, target_k, width, caps, repeats):
    if (
        width < 2
        or not caps
        or not all(1 <= cap <= width for cap in caps)
        or repeats < 1
    ):
        raise ValueError("Invalid width, caps or repeats")
    dynamic = {"threshold": threshold, "target_k": target_k}
    modes = {"fixed_serial": ({}, 1, 1), "dynamic_serial": (dynamic, 1, 1)}
    for cap in sorted({*caps, width}):
        modes[f"fixed_m{cap}"] = ({}, width, cap)
        modes[f"dynamic_m{cap}"] = (dynamic, width, cap)
    for args in modes.values():
        _timed(model, prompt, min(steps, width * 2), *args)
    totals = Counter()
    rows = []
    for r in range(repeats):
        traces = {}
        for name in list(modes) if r % 2 == 0 else reversed(modes):
            row, trace = _timed(model, prompt, steps, *modes[name])
            totals[name] += row["seconds"]
            rows.append(dict(mode=name, repeat=r, **row))
            traces[name] = trace
        for name, trace in traces.items():
            ref = traces[name.split("_")[0] + "_serial"]
            if not all(torch.equal(x, y) for x, y in zip(trace, ref)):
                raise RuntimeError(f"Greedy ID or depth mismatch: {name} repeat {r}")
    return {
        "ctx": prompt.size(1),
        "rows": rows,
        "tokens_per_sec": {k: steps * repeats / t for k, t in totals.items()},
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    experiment_args(p)
    p.add_argument("--ctx", type=int, nargs="+", default=[128, 512])
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--width", type=int, default=8)
    p.add_argument("--caps", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--prompts", type=int, default=1)
    a = p.parse_args(argv)
    model, stream, meta = load_experiment(
        a.checkpoint, a.data, a.group, a.device, a.gate, a.budget, a.threshold
    )
    for length in a.ctx:
        if min(length, a.prompts, a.steps) <= 0 or length * a.prompts > len(stream):
            p.error("Invalid prompt length, count or steps")
        for i in range(a.prompts):
            prompt = torch.tensor(
                stream[i * length : (i + 1) * length].astype("int64"), device=a.device
            )[None]
            result = benchmark(
                model,
                prompt,
                a.steps,
                meta["threshold"],
                a.budget,
                a.width,
                a.caps,
                a.repeats,
            )
            print(
                json.dumps(
                    dict(
                        **meta,
                        **result,
                        prompt=i,
                        device=a.device,
                        dtype=str(model.embed.weight.dtype),
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
