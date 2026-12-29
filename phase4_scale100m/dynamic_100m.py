"""Two-exit inference components. The backbone and its checkpoint stay immutable."""

import copy
import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from infer_100m import KVDecoder, quota
from model_100m import rotate


def rms(x):
    return F.rms_norm(x, (x.size(-1),), eps=1e-6)


def kv_width(model):
    return 2 * model.blocks[1].k * model.blocks[1].s


def second_input(model, base, shallow):
    return model.inject(torch.cat((shallow, base), -1)) + model.depth[1]


def vocabulary(model, hidden):
    return F.linear(model.final(hidden), model.embed.weight)


def _attention(layer, q, k, v, rope, mask=None):
    b, t, _d = q.shape
    q, k, v = (a.view(b, t, -1, layer.s).transpose(1, 2) for a in (q, k, v))
    q, k = rotate(q, rope), rotate(k, rope)
    k, v = (z.repeat_interleave(layer.h // layer.k, dim=1) for z in (k, v))
    return F.scaled_dot_product_attention(
        q, k, v, is_causal=mask is None, attn_mask=mask
    )


def _private_final(block, h, shallow, rope, keep, fraction):
    """Mix *projected* KV only for earlier positions. The diagonal remains private."""
    b, t, d = h.shape
    qkv = block.qkv(block.pre(h))
    q, kv = qkv.split((d, qkv.size(-1) - d), -1)
    public = F.linear(block.pre(shallow), block.qkv.weight[d:])
    public = torch.where(keep, public.lerp(kv, fraction), kv)
    q, pk, pv, sk, sv = (
        z.view(b, t, -1, block.s).transpose(1, 2)
        for z in (q, *public.chunk(2, -1), *kv.chunk(2, -1))
    )
    q, pk, sk = (rotate(a, rope) for a in (q, pk, sk))
    pk, pv, sk, sv = (
        a.repeat_interleave(block.h // block.k, 1) for a in (pk, pv, sk, sv)
    )
    # Reference only. A true single-step decoder can write back after reading.
    prior = torch.ones(t, t, device=h.device, dtype=torch.bool).tril(-1)
    mask = torch.cat((prior, torch.eye(t, device=h.device, dtype=torch.bool)), -1)
    att = F.scaled_dot_product_attention(
        q, torch.cat((pk, sk), 2), torch.cat((pv, sv), 2), attn_mask=mask
    )
    return block.finish(h, att)


@dataclass
class Stops:
    memory: torch.Tensor  # [B,T,4,2*G*head_dim], before RoPE
    exit: torch.Tensor  # [B,T,D], input to the last layer


class HaltProjection(nn.Module):
    """Single packed projection for *all four* missing KVs and the shallow exit.

    At initialization this folds the four RMSNorm gains into the corresponding
    projections. All blocks have identical epsilon. Only the norm is shared.
    """

    def __init__(self, model, use_base=False, own_last=False):
        super().__init__()
        self.use_base = use_base
        self.d = model.config.d_model
        self.size = kv_width(model)
        self.proj = nn.Linear(
            self.d * (1 + int(use_base)),
            4 * self.size + self.d,
            device=model.freq.device,
        )
        self.gain = nn.Parameter(
            torch.ones_like(model.final.weight, dtype=torch.float32)
        )
        self.last = copy.deepcopy(model.blocks[-1]).float() if own_last else None
        with torch.no_grad():
            self.proj.bias.zero_()
            self.proj.weight.zero_()
            self.proj.weight[: 4 * self.size, : self.d].copy_(
                torch.cat(
                    [
                        layer.qkv.weight[self.d :].float() * layer.pre.weight.float()
                        for layer in model.blocks[1:5]
                    ]
                )
            )

    def features(self, base, h):
        return torch.cat((rms(h), rms(base)), -1) if self.use_base else rms(h)

    def forward(self, base, h):
        combined = self.proj(self.features(base, h).to(self.proj.weight.dtype)).to(
            h.dtype
        )
        kv, delta = combined.split((4 * self.size, self.d), -1)
        return Stops(kv.unflatten(-1, (4, self.size)), h + delta)


def shared(model, first, stops, active):
    """Dense reference. Inactive queries are discarded, their packed KV is public."""
    base, h, rope = first
    keep = active.unsqueeze(-1)
    deep = second_input(model, base, h)
    for j, layer in enumerate(model.blocks[1:5]):
        q, kv = layer.qkv(layer.pre(deep)).split(
            (h.size(-1), stops.memory.size(-1)), -1
        )
        kv = torch.where(keep, kv, stops.memory[:, :, j])
        att = _attention(layer, q, *kv.chunk(2, -1), rope)
        deep = layer.finish(deep, att)
    return deep


def last_hidden(model, first, stops, active, deep, fraction=1.0, shallow_layer=None):
    _, h, rope = first
    keep = active.unsqueeze(-1)
    current = torch.where(keep, deep, stops.exit)
    layer = model.blocks[-1]
    if shallow_layer is not None:
        if fraction != 1.0:
            raise ValueError("Private final KV is a separate diagnostic")
        # The two exits may have different weights. They share *one* history.
        qkv = torch.where(
            keep,
            layer.qkv(layer.pre(deep)),
            shallow_layer.qkv(shallow_layer.pre(stops.exit)),
        )
        q, k, v = qkv.split(
            (h.size(-1), kv_width(model) // 2, kv_width(model) // 2), -1
        )
        att = _attention(layer, q, k, v, rope)
        return torch.where(
            keep, layer.finish(deep, att), shallow_layer.finish(stops.exit, att)
        )
    if fraction == 1.0:
        return layer(current, rope)
    return _private_final(layer, current, h, rope, keep, fraction)


def exit_logits(model, halt, active, hidden):
    """Shared vocabulary projection. The learned final gain belongs to stops only."""
    gain = torch.where(active.unsqueeze(-1), 1.0, halt.gain.to(hidden.dtype))
    return F.linear(model.final(hidden) * gain, model.embed.weight)


def routed(model, first, halt, active, *, fraction=1.0):
    """Vectorized, teacher-forced numerical reference for a fixed causal route."""
    if active.dtype != torch.bool or active.shape != first[1].shape[:2]:
        raise ValueError("Expected a [B,T] boolean route")
    stops = halt(*first[:2])
    deep = shared(model, first, stops, active)
    hidden = last_hidden(model, first, stops, active, deep, fraction, halt.last)
    return exit_logits(model, halt, active, hidden)


def shallow_logits(model, first, halt):
    """K=1 endpoint using exactly the same exit as the routed policy."""
    base, h, rope = first
    layer = model.blocks[-1] if halt.last is None else halt.last
    hidden = layer(halt(base, h).exit, rope)
    return F.linear(model.final(hidden) * halt.gain.to(h.dtype), model.embed.weight)


class BenefitGate(nn.Module):
    """A small gate operating before the last block and tied vocabulary projection."""

    def __init__(self, d, width=96, extra=False):
        super().__init__()
        self.extra = extra
        self.net = nn.Sequential(
            nn.Linear(d + 3 * int(extra), width), nn.SiLU(), nn.Linear(width, 1)
        )

    def features(self, base, h):
        z = rms(h.float())
        if self.extra:
            x, y = base.float(), h.float()

            def scale(a):
                return a.square().mean(-1, keepdim=True).clamp_min(1e-8).log()

            z = torch.cat((z, scale(x), scale(y), scale(y - x)), dim=-1)
        return z

    def forward(self, base, h):
        return self.net(self.features(base, h)).squeeze(-1)


@dataclass(frozen=True)
class BudgetFeedback:
    """Quantile feedback from past spending. The declared window length is known."""

    quantiles: tuple[float, ...]
    horizon: int

    def __post_init__(self):
        if (
            not isinstance(self.horizon, int)
            or self.horizon < 1
            or len(self.quantiles) < 2
            or not all(math.isfinite(v) for v in self.quantiles)
            or any(a > b for a, b in zip(self.quantiles, self.quantiles[1:]))
        ):
            raise ValueError(
                "Expected sorted finite quantiles and a positive feedback horizon"
            )

    @classmethod
    def from_calibration(cls, cal):
        return (
            cls(tuple(cal["quantiles"]), cal["horizon"])
            if cal.get("horizon", 0)
            else None
        )

    def take(self, score, left, slots, rate):
        if left == 0 or left == slots:
            return left != 0
        # Positive debt = fewer deep actions than planned, so lower the cutoff.
        desired = rate + (left - rate * slots) / self.horizon
        if desired <= 0 or desired >= 1:
            return desired >= 1
        cut = self.quantiles[round((1 - desired) * (len(self.quantiles) - 1))]
        return score > cut

    def mask(self, scores, left, slots, rate):
        if (
            scores.ndim != 2
            or not 0 <= left <= slots
            or not 0 < scores.size(1) <= slots
        ):
            raise ValueError("Invalid feedback window")
        result = []
        # Prefill transfers the scores once. A single-token decode takes the
        # separate scalar path below, with no additional synchronization.
        for row in scores.detach().tolist():
            remaining = left
            votes = []
            for i, score in enumerate(row):
                vote = self.take(score, remaining, slots - i, rate)
                remaining -= int(vote)
                votes.append(vote)
            result.append(votes)
        return torch.tensor(result, device=scores.device, dtype=torch.bool)


def route(scores, cut, count, feedback=None):
    """Causal full-window decisions, independent of targets and future scores."""
    n = scores.size(1)
    if feedback is None:
        return quota(scores, cut, count, n)
    return feedback.mask(scores, count, n, count / n)


def _attend(q, k, v, mask, causal):
    # A one-token query has the same full valid prefix for every head in a
    # group. Treat the query heads per group as a short query axis. No materialized
    # repeat of the entire KV prefix, even on backends without native GQA.
    if q.size(-2) == 1 and not causal and mask is None:
        return single_query(q, k, v)
    if q.is_cuda and _NATIVE_GQA and mask is None:
        return F.scaled_dot_product_attention(
            q, k, v, is_causal=causal, enable_gqa=True
        )
    ratio = q.size(1) // k.size(1)
    if ratio != 1:
        k, v = (a.repeat_interleave(ratio, 1) for a in (k, v))
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)


def single_query(q, k, v, mask=None):
    grouped = q.reshape(q.size(0), k.size(1), -1, q.size(-1))
    return F.scaled_dot_product_attention(grouped, k, v, attn_mask=mask).reshape_as(q)


_NATIVE_GQA = tuple(map(int, torch.__version__.split(".")[:2])) >= (2, 5)


class DynamicKV(KVDecoder):
    """B=1, compact GQA cache with sparse second-pass queries.

    A missing gate means fixed K. For mixed windows, predict all halted KV in
    one matmul, write it once, and skip all four corresponding attention/FFNs.
    The window budget is an integer on the host, also after a batched prefill.
    """

    def __init__(
        self,
        model,
        capacity,
        *,
        halt=None,
        gate=None,
        threshold=None,
        target_k=None,
        k=2,
        fraction=1.0,
        feedback=None,
    ):
        if feedback is not None and target_k is None:
            raise ValueError("Budget feedback needs a target K")
        self.feedback = feedback
        if (gate is None) != (threshold is None) or (gate is not None and halt is None):
            raise ValueError(
                "A dynamic policy needs a gate, threshold and halt projection"
            )
        if not 0 <= fraction <= 1 or (
            fraction != 1 and halt is not None and halt.last is not None
        ):
            raise ValueError("Invalid final KV fraction or incompatible shallow layer")
        super().__init__(model, capacity, k, threshold, target_k)
        self.halt, self.gate, self.fraction = halt, gate, fraction
        self.first_input = getattr(model, "first_input", None)
        self.depth_ids = torch.tensor(
            [1, 2], dtype=torch.long, device=model.freq.device
        )

    def begin_window(self, length):
        super().begin_window(length)
        self.rate = None if self.remaining is None else self.remaining / length

    def _decide(self, base, h, span):
        """No per-token cumsum, gather, or device read for forced decisions."""
        n = h.size(1)
        slots, left = self.window_end - self.pos, self.remaining
        if self.gate is None:
            take = self.k == 2
        elif left == 0 or left == slots:
            take = left != 0
        elif n == 1:
            score = self.gate(base, h).item()
            take = (
                score > self.threshold
                if self.feedback is None
                else self.feedback.take(score, left, slots, self.rate)
            )
        else:
            s = self.gate(base, h)
            vote = (
                quota(s, self.threshold, left, slots)
                if self.feedback is None
                else self.feedback.mask(s, left, slots, self.rate)
            )
            active = vote[0].nonzero().flatten()
            if 0 < active.numel() < n:
                if left is not None:
                    self.remaining -= active.numel()
                halted = (~vote[0]).nonzero().flatten()
                return active, halted, vote.long() + 1
            take = active.numel() > 0
        if take and left is not None:
            self.remaining -= n
        depth = self.depth_ids[int(take)].expand(1, n)
        return (span, None, depth) if take else (None, span, depth)

    def _write_stops(self, memory, index, rope):
        layer = self.model.blocks[1]
        # [B,N,4,2,G,S] -> [4,2,B,G,N,S]. No Q projection, attention, or FFN.
        packed = memory.view(1, -1, 4, 2, layer.k, layer.s).permute(2, 3, 0, 4, 1, 5)
        self.cache[5:9, 0, :, :, index] = rotate(packed[:, 0], rope)
        self.cache[5:9, 1, :, :, index] = packed[:, 1]

    def _read(self, layer, slot, qkv, rope, end, index, mask, public=None):
        n = qkv.size(1)
        qk, v = (
            qkv.view(1, n, -1, layer.s)
            .transpose(1, 2)
            .split((layer.h + layer.k, layer.k), 1)
        )
        q, k = rotate(qk, rope).split((layer.h, layer.k), 1)
        keys, values = self.cache[slot, :, :, :, :end].unbind()
        keys[:, :, index], values[:, :, index] = k, v
        causal = n > 1 and mask is None
        if public is None:
            return _attend(q, keys, values, mask, causal)

        # Read own true KV, then expose only the chosen mixture to the future.
        if n == 1:
            result = _attend(q, keys, values, None, False)
        pk, pv = public.view(1, n, -1, layer.s).transpose(1, 2).chunk(2, 1)
        keys[:, :, index], values[:, :, index] = rotate(pk, rope), pv
        if n == 1:
            return result
        past = self.positions[:end] < self.positions[index, None]
        mask = torch.cat((past, torch.eye(n, dtype=torch.bool, device=q.device)), -1)
        return _attend(
            q, torch.cat((keys, k), 2), torch.cat((values, v), 2), mask, False
        )

    def _step(self, layer, slot, x, rope, end, index, mask):
        qkv = layer.qkv(layer.pre(x))
        return layer.finish(x, self._read(layer, slot, qkv, rope, end, index, mask))

    def _last(self, current, h, active, halted, rope, end, span, mask):
        normal = self.model.blocks[-1]
        shallow = None if self.halt is None else self.halt.last
        if shallow is None or halted is None:
            layer = normal
        elif active is None:
            layer = shallow
        else:
            # Two sets of weights in one prefill, but each row executes only once.
            qkv = h.new_empty(1, h.size(1), normal.qkv.out_features)
            for part, layer in ((active, normal), (halted, shallow)):
                qkv[:, part] = layer.qkv(layer.pre(current[:, part]))
            att = self._read(normal, -1, qkv, rope, end, span, mask)
            result = torch.empty_like(current)
            for part, layer in ((active, normal), (halted, shallow)):
                result[:, part] = layer.finish(current[:, part], att[:, :, part])
            return result
        if self.fraction == 1.0 or active is None:
            return self._step(layer, -1, current, rope, end, span, mask)
        qkv = layer.qkv(layer.pre(current))
        d = h.size(-1)
        public = qkv[..., d:].clone()
        part = slice(None) if active is span else active
        short = F.linear(layer.pre(h[:, part]), layer.qkv.weight[d:])
        public[:, part] = short.lerp(public[:, part], self.fraction)
        return layer.finish(
            current, self._read(layer, -1, qkv, rope, end, span, mask, public)
        )

    @torch.inference_mode()
    def push(self, ids, last_only=False):
        if ids.ndim != 2 or ids.size(0) != 1 or not ids.size(1):
            raise ValueError("Expected [1,T] with T > 0")
        m, start, end = self.model, self.pos, self.pos + ids.size(1)
        if end > self.window_end:
            raise ValueError("KV window exceeded")
        span = slice(start, end)
        rope = tuple(z[span] for z in self.rope)
        mask = None
        if start and ids.size(1) > 1:
            mask = self.positions[:end] <= self.positions[span, None]
        base = self._step(m.blocks[0], 0, m.embed(ids), rope, end, span, mask)
        h = base + m.depth[0] if self.first_input is None else self.first_input(base)
        for j in range(1, 5):
            h = self._step(m.blocks[j], j, h, rope, end, span, mask)
        active, halted, depths = self._decide(base, h, span)
        current = h
        if halted is not None and self.halt is not None:
            if halted is span:
                stops = self.halt(base, h)
                index, angles = span, rope
                current = stops.exit
            else:
                stops = self.halt(base[:, halted], h[:, halted])
                index = start + halted
                angles = tuple(z[index] for z in self.rope)
                current = torch.empty_like(h)
                current[:, halted] = stops.exit
            if self.k == 2:
                self._write_stops(stops.memory, index, angles)
        if active is not None:
            if active is span:
                index, angles, allowed = span, rope, mask
                deep = second_input(m, base, h)
            else:
                index = start + active
                angles = tuple(z[index] for z in self.rope)
                allowed = self.positions[:end] <= index[:, None]
                deep = second_input(m, base[:, active], h[:, active])
            for j in range(1, 5):
                deep = self._step(m.blocks[j], 4 + j, deep, angles, end, index, allowed)
            if active is span:
                current = deep
            else:
                current[:, active] = deep
        hidden = self._last(current, h, active, halted, rope, end, span, mask)
        self.pos = end
        rows = slice(-1, None) if last_only else slice(None)
        out = m.final(hidden[:, rows])
        if halted is not None and self.halt is not None:
            gain = self.halt.gain.to(out.dtype)
            if halted is not span:
                gain = torch.where((depths[:, rows] == 1).unsqueeze(-1), gain, 1.0)
            out = out * gain
        return F.linear(out, m.embed.weight), depths
