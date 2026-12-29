"""Exact teacher-forced read objectives, conditional on causal public writes."""

import copy
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from infer_100m import load_model, quota
from model_100m import rotate


def _check(scores, slots):
    if (
        scores.ndim != 2
        or not isinstance(slots, int)
        or not 0 <= slots <= scores.size(1)
    ):
        raise ValueError("Expected scores [B,M], integer slots in [0,M]")


def dp_marginals(scores, slots):
    """§6 backward costs are equivalent to this forward probability DP.

    Interior q = sigmoid(score + logit(b/n)). Unreachable states have zero mass.
    """
    _check(scores, slots)
    scores = scores.double()
    batch, length = scores.shape
    if not length:
        return scores
    b = torch.arange(slots + 1, dtype=scores.dtype, device=scores.device)
    mass = (b == slots).to(scores.dtype).expand(batch, -1)
    probabilities = []
    for t, score in enumerate(scores.unbind(1)):
        n = length - t
        prior = b.clamp_min(1).log() - (n - b).clamp_min(1).log()
        q = (score[:, None] + prior).sigmoid()
        q = torch.where(b == 0, 0.0, torch.where(b >= n, 1.0, q))
        used = mass * q
        probabilities.append(used.sum(1))
        mass = mass * (1 - q) + F.pad(used[:, 1:], (0, 1))
    return torch.stack(probabilities, 1)


def linear_marginals(scores, slots):
    """§12.4 real remaining budget. A different policy from the integer DP."""
    _check(scores, slots)
    scores = scores.double()
    batch, length = scores.shape
    if not length:
        return scores
    b = scores.new_full((batch,), slots)
    probabilities = []
    for t, score in enumerate(scores.unbind(1)):
        n = length - t
        if n == 1:
            probabilities.append(b + 0 * score)  # also differentiable for M=1
            break
        # At either equality differentiate only the central formula. Clamp
        # would also propagate through an interval endpoint at the same time.
        below, above = b < 1, b > n - 1
        low = torch.where(above, b - (n - 1), 0.0)
        high = torch.where(below, b, 1.0)
        # logit((b/n-low)/(high-low)), simplified for both narrow intervals.
        # At zero width the finite shift is immaterial.
        centered = torch.where(below, 1.0, torch.where(above, float(n - 1), b))
        shift = centered.log() - (n - centered).log()
        x = low + (high - low) * (score + shift).sigmoid()
        probabilities.append(x)
        b = (b - x).clamp(0, n - 1)  # keep the graph across positions
    return torch.stack(probabilities, 1)


@torch.no_grad()
def round_reads(x, slots, generator=None):
    """Online level-set rounding with fresh independent draws at each candidate."""
    _check(x, slots)
    x = x.double()
    batch, length = x.shape
    if not length:
        return x.bool()
    if not ((x >= 0) & (x <= 1)).all() or not torch.allclose(
        x.sum(1), x.new_full((batch,), slots), rtol=0, atol=1e-9
    ):
        raise ValueError("Invalid read marginals")
    draws = torch.rand(x.shape, generator=generator, device=x.device, dtype=x.dtype)
    real = x.new_zeros(batch)
    actual = torch.zeros_like(real, dtype=torch.long)
    decisions = []
    for t, value in enumerate(x.unbind(1)):
        floor = real.floor()
        r = real - floor
        lower = actual == floor
        prob = torch.where(
            r + value <= 1,
            torch.where(lower, value / (1 - r), 0.0),
            torch.where(lower, 1.0, (r + value - 1) / r.clamp_min(1e-300)),
        )
        left = slots - actual
        take = (left > 0) & ((left == length - t) | (draws[:, t] < prob))
        decisions.append(take)
        actual += take.long()
        real += value
    return torch.stack(decisions, 1)


def _read(block, current, shallow, write, rope):
    """Attend to public KV strictly before t, and private KV on the diagonal."""
    batch, length, _d = current.shape

    def project(x):
        q, k, v = (
            block.qkv(block.pre(x))
            .view(batch, length, -1, block.s)
            .transpose(1, 2)
            .split([block.h, block.k, block.k], 1)
        )
        return rotate(q, rope), rotate(k, rope), v

    # Match routed_head's mixed projection and native SDPA for every writer.
    # A private read must never change the rounding of any future public KV.
    public_q, k, v = project(torch.where(write.squeeze(1), current, shallow))
    public = k, v
    k, v = (z.repeat_interleave(block.h // block.k, 1) for z in public)
    public_att = F.scaled_dot_product_attention(public_q, k, v, is_causal=True)
    q, self_k, self_v = project(current)
    self_k, self_v = (
        z.repeat_interleave(block.h // block.k, 1) for z in (self_k, self_v)
    )
    # Replace the score before softmax and correct only the diagonal value.
    # Keep the FP64 reference intact. Casting alone would let autocast round @.
    with torch.autocast(q.device.type, enabled=False):
        dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        q, k, v, self_k, self_v = (z.to(dtype) for z in (q, k, v, self_k, self_v))
        logits = q @ k.transpose(-1, -2)
        diagonal = torch.eye(length, dtype=torch.bool, device=q.device)
        logits = torch.where(diagonal, (q * self_k).sum(-1, keepdim=True), logits)
        logits = (logits * block.s**-0.5).masked_fill(
            ~diagonal.new_ones(length, length).tril(), -torch.inf
        )
        weights = logits.softmax(-1)
        att = weights @ v + weights.diagonal(dim1=-2, dim2=-1).unsqueeze(-1) * (
            self_v - v
        )
    att = torch.where(write, public_att, att.to(public_att.dtype))
    return block.finish(current, att), public


def _gate_scores(gate, z):
    """Match gate_scores even inside backbone autocast, retaining FP64 tests."""
    with torch.autocast(z.device.type, enabled=False):
        return gate(z.to(gate[0].weight.dtype)).squeeze(-1)


@dataclass
class Exits:
    shallow: torch.Tensor  # [B,T,V]
    deep: torch.Tensor
    scores: torch.Tensor  # [B,T]
    writes: torch.Tensor  # [B,T] bool
    public: tuple  # five pairs of [B,KV,T,D_head]

    def select(self, private):
        if (
            private.shape != self.writes.shape
            or private.dtype != torch.bool
            or (private & self.writes).any()
        ):
            raise ValueError("Expected disjoint boolean private/read and write masks")
        return torch.where(
            (private | self.writes).unsqueeze(-1), self.deep, self.shallow
        )


def read_plan(exits, total, method="linear"):
    """Return non-write marginals [B,T-W] in causal order."""
    scores, writes = exits.scores, exits.writes
    counts = writes.sum(1)
    if not (counts == counts[0]).all():
        raise ValueError("Use the same number of writes per batch row")
    w = int(counts[0])
    candidates = scores[~writes].reshape(scores.size(0), scores.size(1) - w)
    if method == "linear":
        return linear_marginals(candidates, total - w)
    if method == "dp":
        return dp_marginals(candidates, total - w)
    raise ValueError("Expected linear or dp")


def _losses(exits, targets):
    if targets.shape != exits.scores.shape or (targets < 0).any():
        raise ValueError("Use unpadded [B,T] targets")

    def loss(logits):
        if logits.dtype in (torch.bfloat16, torch.float16):
            logits = logits.float()
        return F.cross_entropy(logits.transpose(1, 2), targets, reduction="none")

    return loss(exits.shallow), loss(exits.deep)


def expected_ce(exits, targets, total, method="linear"):
    x = read_plan(exits, total, method)
    p = torch.ones_like(exits.scores, dtype=x.dtype).masked_scatter(~exits.writes, x)
    shallow, deep = _losses(exits, targets)
    return ((1 - p) * shallow + p * deep).mean()


@torch.no_grad()
def oracle_ce(exits, targets, total):
    """Offline lower bound at fixed writes. Never use future labels for routing."""
    shallow, deep = _losses(exits, targets)
    w = exits.writes.sum(1)
    if not (w == w[0]).all() or not int(w[0]) <= total <= targets.size(1):
        raise ValueError("Expected common W <= total <= T")
    base = torch.where(exits.writes, deep, shallow)
    gain = (shallow - deep).masked_fill(exits.writes, -torch.inf)
    improvement = gain.topk(total - int(w[0]), dim=1).values
    return (base.double().sum() - improvement.double().sum()) / targets.numel()


class ExactLoopLM(nn.Module):
    """Wrap an existing LoopedLM. Reader and writer have separate gate copies.

    Use from_checkpoint for a frozen backbone and an independent trainable reader.
    An explicitly supplied write mask can replay any fixed writer.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model
        dtype = (
            torch.float64
            if model.gate[0].weight.dtype == torch.float64
            else torch.float32
        )
        self.reader = copy.deepcopy(model.gate).to(dtype).requires_grad_(True)
        self.writer = copy.deepcopy(model.gate).to(dtype).requires_grad_(True)

    @classmethod
    def from_checkpoint(cls, path, device="cpu"):
        model, _ = load_model(path, device)
        return cls(model)

    def writer_loss(self, ids, rows):
        """Supervise only the writer on B interventions for one *training* window."""
        if ids.ndim != 2 or ids.size(0) != 1 or not rows:
            raise ValueError("Need one training window and its intervention rows")
        positions = [row["t"] for row in rows]
        if min(positions) < 0 or max(positions) >= ids.size(1):
            raise ValueError("Intervention outside window")
        with torch.no_grad():
            z = self.model.first_pass(ids)[1][0, positions]
        pred = _gate_scores(self.writer, z)
        return F.huber_loss(
            pred, pred.new_tensor([r["phi_S"] + r["phi_C"] for r in rows])
        )

    def forward(self, ids, *, write_slots=0, threshold=0.0, writes=None):
        if ids.ndim != 2 or not ids.numel():
            raise ValueError("Expected nonempty [B,T]")
        model = self.model
        base, z, rope = model.first_pass(ids)
        if writes is None:
            _check(ids, write_slots)
            with torch.no_grad():
                if write_slots in (0, ids.size(1)):
                    writes = torch.full_like(ids, bool(write_slots), dtype=torch.bool)
                else:
                    vote = _gate_scores(self.writer, z)
                    writes = quota(vote, threshold, write_slots, ids.size(1))
        elif write_slots or writes.shape != ids.shape or writes.dtype != torch.bool:
            raise ValueError("Supply either write_slots or a boolean [B,T] mask")
        scores = _gate_scores(self.reader, z)
        write = writes[:, None, :, None]
        h = model.inject(torch.cat((z, base), -1)) + model.depth[1]
        public = []
        for block in model.blocks[1:5]:
            h, kv = _read(block, h, z, write, rope)
            public.append(kv)
        deep, kv = _read(model.blocks[-1], h, z, write, rope)
        public.append(kv)
        # At non-writers the diagonal is z. Writers always emit deep logits,
        # so running the original head on mixed inputs gives the shallow table.
        shallow = model.head(torch.where(writes.unsqueeze(-1), h, z), rope)
        logits = F.linear(model.final(deep), model.embed.weight)
        return Exits(shallow, logits, scores, writes, tuple(public))

    @torch.no_grad()
    def sample(self, ids, total, *, generator=None, **kwargs):
        """Realize the linear policy on fixed inputs. 0=stop, 1=read, 2=write."""
        exits = self(ids, **kwargs)
        x = read_plan(exits, total)
        slots = total - (ids.size(1) - x.size(1))
        reads = torch.zeros_like(exits.writes).masked_scatter(
            ~exits.writes, round_reads(x, slots, generator)
        )
        return exits.select(reads), reads.long() + 2 * exits.writes.long()


def train_step(net, optimizer, ids, targets, total, *, method="linear", **kwargs):
    """One conditional update. No sampling of private reads or writer gradients."""
    optimizer.zero_grad(set_to_none=True)
    exits = net(ids, **kwargs)
    loss = expected_ce(exits, targets, total, method)
    loss.backward()
    # This conditional step is for the reader. With no routing choice, skip
    # the entire step, including AdamW decay, step counters and momentum.
    if int(exits.writes[0].sum()) < total < ids.size(1):
        optimizer.step()
    return loss.detach()
