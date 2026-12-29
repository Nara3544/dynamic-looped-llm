"""B=1 autoregressive GQA cache for the two-exit LoopedLM."""

import argparse
import copy
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from model_100m import Config, LoopedLM, rotate
from train_section import sha


def load_model(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    sig = state["signature"]
    if sig.get("variant", "looped") != "looped":
        raise ValueError("Expected a LoopedLM checkpoint")
    model = LoopedLM(Config(**sig["config"]))
    model.load_state_dict(state["model"])
    return model.eval().requires_grad_(False).to(device), sig


def inference_model(model):
    """Match calibration, scoring and decode precision without rounding the source."""
    if not model.freq.is_cuda:
        return model
    if not torch.cuda.is_bf16_supported():
        raise ValueError("CUDA BF16 required")
    # Keep the small gate and RoPE frequencies at their original FP32 precision.
    net = copy.deepcopy(model).bfloat16()
    net.freq = model.freq
    net.gate = model.gate
    return net


def quota(scores, threshold, remaining, slots):
    """Enforce an optional fixed budget using only the current and past votes."""
    yes = scores > threshold
    if remaining is None:
        return yes
    before = yes.long().cumsum(-1) - yes.long()
    skipped = torch.arange(scores.size(-1), device=scores.device) - before
    return (before < remaining) & (yes | (skipped >= slots - remaining))


class KVDecoder:
    """One cache per effective block. Position is absolute across calls to push."""

    def __init__(self, model, capacity, k=2, threshold=None, target_k=None):
        if capacity < 1 or k not in (1, 2) or (threshold is not None and k != 2):
            raise ValueError("Need capacity > 0 and K=1, K=2 or a K=2 gate")
        if target_k is not None and (threshold is None or not 1 <= target_k <= 2):
            raise ValueError("A quota needs a gate and 1 <= target_k <= 2")
        self.model, self.k, self.threshold = model, k, threshold
        self.pos, self.capacity = 0, capacity
        self.target_k = target_k
        self.begin_window(capacity)
        c = model.config
        self.cache = model.embed.weight.new_empty(
            2 + 4 * k, 2, 1, c.n_kv_heads, capacity, c.d_model // c.n_heads
        )
        self.positions = torch.arange(capacity, device=model.freq.device)
        angle = torch.outer(self.positions.float(), model.freq.float())
        self.rope = angle.cos(), angle.sin()

    def begin_window(self, length):
        """Reset just the budget. Keep all previous keys, values and positions."""
        if not 0 < length <= self.capacity - self.pos:
            raise ValueError("Invalid window length")
        self.window_end = self.pos + length
        self.remaining = (
            None if self.target_k is None else round((self.target_k - 1) * length)
        )

    def _block(self, layer, slot, h, rope, end, index, mask):
        """Run only the supplied queries, attending to the entire valid prefix."""
        b, t, _d = h.shape
        q, key, value = (
            layer.qkv(layer.pre(h))
            .view(b, t, -1, layer.s)
            .transpose(1, 2)
            .split([layer.h, layer.k, layer.k], 1)
        )
        q, key = rotate(q, rope), rotate(key, rope)
        keys, values = self.cache[slot, :, :, :, :end].unbind()
        keys[:, :, index], values[:, :, index] = key, value
        keys, values = (
            z.repeat_interleave(layer.h // layer.k, dim=1) for z in (keys, values)
        )
        att = F.scaled_dot_product_attention(
            q, keys, values, attn_mask=mask, is_causal=mask is None and t > 1
        )
        return layer.finish(h, att)

    def _halt(self, layer, slot, h, rope, index):
        # One KV-only projection per shared layer, straight from the exit state.
        kv = F.linear(layer.pre(h), layer.qkv.weight[h.size(-1) :])
        key, value = (
            kv.view(1, h.size(1), 2 * layer.k, layer.s).transpose(1, 2).chunk(2, 1)
        )
        self.cache[slot, 0, :, :, index] = rotate(key, rope)
        self.cache[slot, 1, :, :, index] = value

    @torch.inference_mode()
    def push(self, ids, last_only=False):
        if ids.ndim != 2 or ids.size(0) != 1 or not ids.size(1):
            raise ValueError("Expected [1, T] with T > 0")
        m, start, end = self.model, self.pos, self.pos + ids.size(1)
        if end > self.window_end:
            raise ValueError("KV window exceeded")
        span = slice(start, end)
        rope = tuple(z[span] for z in self.rope)
        mask = None
        if start and ids.size(1) > 1:
            mask = self.positions[:end] <= self.positions[span, None]
        base = self._block(m.blocks[0], 0, m.embed(ids), rope, end, span, mask)
        h = base + m.depth[0]
        for j in range(1, 5):
            h = self._block(m.blocks[j], j, h, rope, end, span, mask)

        depths = torch.full_like(ids, self.k)
        active, halted = span, None
        if self.threshold is not None:
            votes = quota(
                m.gate_scores(h),
                self.threshold,
                self.remaining,
                self.window_end - start,
            )
            depths = 1 + votes.long()
            if self.remaining is not None:
                self.remaining = self.remaining - votes.sum()
            if ids.size(1) == 1:
                if not votes.item():
                    active, halted = None, span
            else:
                active = votes[0].nonzero().flatten()
                halted = (~votes[0]).nonzero().flatten()
                if not active.numel():
                    active, halted = None, span
                elif not halted.numel():
                    active, halted = span, None
        if halted is not None:
            frozen = h if halted is span else h[:, halted]
            index = span if halted is span else start + halted
            frozen_rope = tuple(z[index] for z in self.rope)
            for j in range(1, 5):
                self._halt(m.blocks[j], 4 + j, frozen, frozen_rope, index)
        if self.k == 2 and active is not None:
            current, initial, index, positions = h, base, span, rope
            if active is not span:
                current, initial = h[:, active], base[:, active]
                index = start + active
                positions = tuple(z[index] for z in self.rope)
                active_mask = self.positions[:end] <= index[:, None]
            else:
                active_mask = mask
            deep = m.inject(torch.cat((current, initial), -1)) + m.depth[1]
            for j in range(1, 5):
                deep = self._block(
                    m.blocks[j], 4 + j, deep, positions, end, index, active_mask
                )
            if active is span:
                h = deep
            else:
                h[:, active] = deep
        h = self._block(m.blocks[-1], -1, h, rope, end, span, mask)
        self.pos = end
        return F.linear(m.final(h[:, -1:] if last_only else h), m.embed.weight), depths


@torch.inference_mode()
def generate(model, prompt, steps, *, k=2, threshold=None, target_k=None):
    """Yield greedy next IDs with the depth of the input that predicted each."""
    if steps < 1:
        raise ValueError("Need positive steps")
    engine = KVDecoder(model, prompt.size(1) + steps - 1, k, threshold, target_k)
    # Prefill and decode are separate budgets so prompt votes cannot consume
    # every continuation in the measured interval.
    engine.begin_window(prompt.size(1))
    x = prompt
    for i in range(steps):
        if i == 1:
            engine.begin_window(steps - 1)
        logits, depths = engine.push(x, last_only=True)
        x = logits[:, -1].argmax(-1, keepdim=True)
        yield x, depths[:, -1:]


def windows_memory():
    """WDDM per-process snapshot, outside the timer. Unavailable is not zero."""
    if os.name != "nt":
        return None
    cmd = (
        "$p=Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory "
        f"| Where-Object Name -like 'pid_{os.getpid()}_*'; "
        "if ($p) { ($p | Measure-Object SharedUsage -Sum).Sum }"
    )
    try:
        out = subprocess.check_output(
            ["powershell.exe", "-NoProfile", "-Command", cmd],
            timeout=15,
            stderr=subprocess.DEVNULL,
        )
        return int(out.strip()) / 2**20
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


@torch.inference_mode()
def benchmark(model, prompt, steps, **policy):
    """Time decode after prompt prefill. Include the gate sync and greedy choice."""
    if steps < 1:
        raise ValueError("Need positive steps")
    cuda = prompt.is_cuda

    def sync():
        if cuda:
            torch.cuda.synchronize(prompt.device)

    list(generate(model, prompt, min(steps, 5), **policy))
    sync()
    if cuda:
        torch.cuda.reset_peak_memory_stats(prompt.device)
    stream = generate(model, prompt, steps + 1, **policy)
    next(stream)
    sync()
    start = time.perf_counter()
    trace = list(stream)
    sync()
    seconds = time.perf_counter() - start
    return {
        "ctx": prompt.size(1),
        "batch": 1,
        "steps": steps,
        "seconds": seconds,
        "tokens_per_sec": steps / seconds,
        "mean_k": torch.cat([d for _, d in trace]).float().mean().item(),
        "peak_allocated_mib": torch.cuda.max_memory_allocated(prompt.device) / 2**20
        if cuda
        else None,
        "peak_reserved_mib": torch.cuda.max_memory_reserved(prompt.device) / 2**20
        if cuda
        else None,
        "shared_snapshot_mib": windows_memory() if cuda else None,
    }


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--gate", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--ctx", type=int, nargs="+", default=[128, 512])
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--budget", type=float, nargs="+", default=[1.3, 1.6, 1.98])
    a = p.parse_args(argv)
    model, sig = load_model(a.checkpoint, a.device)
    gate = torch.load(a.gate, map_location="cpu", weights_only=True)
    if gate["checkpoint_sha256"] != sha(a.checkpoint):
        p.error("Gate belongs to another checkpoint")
    model.gate.load_state_dict(gate["gate"])
    model = inference_model(model)
    manifest = a.data / "manifest.json"
    source = a.data / "val_general.bin"
    if (
        sha(manifest) != sig["data"]
        or sha(source)
        != json.loads(manifest.read_text())["validation"]["general"]["sha256"]
    ):
        p.error("Incompatible prompt data")
    ids = np.fromfile(source, dtype="<u2")
    policies = {"fixed_2": {"k": 2}, "fixed_1": {"k": 1}}
    for budget in a.budget:
        if f"{budget:.2f}" not in gate["thresholds"] or budget != round(budget, 2):
            p.error(f"No calibrated threshold for budget {budget}")
        policies[f"gate_{budget:.2f}"] = {
            "threshold": gate["thresholds"][f"{budget:.2f}"],
            "target_k": budget,
        }
    for ctx in a.ctx:
        if not 0 < ctx <= len(ids):
            p.error("Invalid prompt length")
        prompt = torch.tensor(ids[:ctx].astype("int64"), device=a.device)[None]
        baseline = None
        for name, policy in policies.items():
            row = benchmark(model, prompt, a.steps, **policy)
            if name == "fixed_2":
                baseline = row["tokens_per_sec"]
            row["speedup_vs_k2"] = row["tokens_per_sec"] / baseline
            print(
                json.dumps(
                    dict(policy=name, dtype=str(model.embed.weight.dtype), **row)
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
