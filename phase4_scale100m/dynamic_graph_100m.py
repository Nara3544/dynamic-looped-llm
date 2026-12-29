"""Optional CUDA Graphs for B=1 greedy decoding with an exact, host-side quota.

Capture once per capacity. The fixed baseline uses a single graph with no host
read. Dynamic decoding reads just the scalar gate and replays one of two tails.
All buffers have stable addresses. The same kernels also run eagerly on CPU for
parity testing. This module never creates a CUDA context on CPU-only machines.
"""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from dynamic_100m import DynamicKV, second_input, single_query
from model_100m import rotate


@dataclass
class Prefix:
    base: torch.Tensor
    shallow: torch.Tensor
    rope: tuple
    allowed: torch.Tensor


class StaticDecode:
    """One mutable workspace per decoding stream, shared by the paired policies."""

    @torch.inference_mode()
    def __init__(self, model, halt, gate, capacity, *, capture):
        device = model.freq.device
        if capture and device.type != "cuda":
            raise ValueError("Graph capture requires a CUDA model")
        self.model, self.halt, self.gate = model, halt, gate
        self.capacity = capacity
        storage = DynamicKV(model, capacity)
        self.cache = storage.cache.zero_()
        self.rope = storage.rope
        self.positions = storage.positions
        self.position = torch.zeros(1, device=device, dtype=torch.long)
        self.token = torch.zeros(1, 1, device=device, dtype=torch.long)
        self.tokens = torch.zeros(1, capacity, device=device, dtype=torch.long)
        self.graphs = {}
        if capture:
            self._capture()

    def _block(self, block, slot, h, rope, allowed):
        qkv = block.qkv(block.pre(h)).view(1, 1, -1, block.s).transpose(1, 2)
        qk, v = qkv.split((block.h + block.k, block.k), 1)
        q, k = rotate(qk, rope).split((block.h, block.k), 1)
        keys, values = self.cache[slot].unbind()
        keys.index_copy_(2, self.position, k)
        values.index_copy_(2, self.position, v)
        return block.finish(h, single_query(q, keys, values, allowed))

    def _prefix(self):
        rope = tuple(v.index_select(0, self.position) for v in self.rope)
        allowed = (self.positions <= self.position).view(1, 1, 1, -1)
        m = self.model
        base = self._block(m.blocks[0], 0, m.embed(self.token), rope, allowed)
        h = m.first_input(base) if hasattr(m, "first_input") else base + m.depth[0]
        for j in range(1, 5):
            h = self._block(m.blocks[j], j, h, rope, allowed)
        return Prefix(base, h, rope, allowed)

    def _scored(self):
        prefix = self._prefix()
        return prefix, self.gate(prefix.base, prefix.shallow)

    def _finish(self, state, deep):
        m, rope, valid = self.model, state.rope, state.allowed
        last = m.blocks[-1]
        if deep:
            h = second_input(m, state.base, state.shallow)
            for j in range(1, 5):
                h = self._block(m.blocks[j], 4 + j, h, rope, valid)
        else:
            stops = self.halt(state.base, state.shallow)
            h = stops.exit
            layer = m.blocks[1]
            kv = stops.memory.view(1, 1, 4, 2, layer.k, layer.s)
            key, value = kv.permute(3, 2, 0, 4, 1, 5).unbind()
            self.cache[5:9, 0].index_copy_(3, self.position, rotate(key, rope))
            self.cache[5:9, 1].index_copy_(3, self.position, value)
            if self.halt.last is not None:
                last = self.halt.last
        out = m.final(self._block(last, -1, h, rope, valid))
        if not deep:
            out = out * self.halt.gain.to(out.dtype)
        logits = F.linear(out, m.embed.weight)
        self.token.copy_(logits.argmax(-1))
        self.tokens.index_copy_(1, self.position, self.token)
        self.position.add_(1)
        return logits

    def _capture(self):
        device = self.model.freq.device
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))

        def record(name, function):
            self.position.zero_()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                result = function()
            self.graphs[name] = graph, result
            return result

        with torch.cuda.device(device), torch.cuda.stream(stream):
            # All branches need library workspaces initialized before capture.
            for _ in range(3):
                self.position.zero_()
                state, _score = self._scored()
                self._finish(state, False)
                self.position.zero_()
                self._finish(state, True)
            prefix, _ = record("prefix", self._scored)
            record("short", lambda: self._finish(prefix, False))
            record("long", lambda: self._finish(prefix, True))
            record("fixed2", lambda: self._finish(self._prefix(), True))
        torch.cuda.current_stream(device).wait_stream(stream)

    def _replay(self, key):
        graph, result = self.graphs[key]
        graph.replay()
        return result

    @torch.inference_mode()
    def reset(self, decoder, token):
        if (
            decoder.model is not self.model
            or decoder.k != 2
            or decoder.fraction != 1.0
            or decoder.window_end > self.capacity
            or decoder.gate is not None
            and (decoder.gate is not self.gate or decoder.halt is not self.halt)
        ):
            raise ValueError("Incompatible B=1 decoding policy or capture capacity")
        n = decoder.pos
        self.cache.zero_()
        self.cache[..., :n, :].copy_(decoder.cache[..., :n, :])
        self.position.fill_(n)
        self.token.copy_(token)

    @torch.inference_mode()
    def advance(self, decoder):
        """Advance this workspace. The eager cache is not needed after reset."""
        if decoder.pos >= decoder.window_end or decoder.pos >= self.capacity:
            raise ValueError("Static decode window exceeded")
        if decoder.gate is None:
            deep = True
            logits = (
                self._replay("fixed2")
                if self.graphs
                else self._finish(self._prefix(), True)
            )
        else:
            prefix, score = self._replay("prefix") if self.graphs else self._scored()
            left, slots = decoder.remaining, decoder.window_end - decoder.pos
            if left == 0 or left == slots:
                deep = left != 0
            elif decoder.feedback is not None:
                deep = decoder.feedback.take(score.item(), left, slots, decoder.rate)
            else:
                deep = score.item() > decoder.threshold
            if left is not None:
                decoder.remaining -= int(deep)
            logits = (
                self._replay("long" if deep else "short")
                if self.graphs
                else self._finish(prefix, deep)
            )
        decoder.pos += 1
        return logits, 1 + int(deep)
