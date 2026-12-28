"""Causal halting for the six-block B2_plus. All depth numbers start at one."""

import torch
import torch.nn.functional as F
from torch import nn

T = 512
# Number of tokens entering passes 2, 3, 4 per complete context.
BUDGETS = {"1.60": (282, 20, 5), "1.80": (385, 20, 5), "1.96": (477, 20, 5)}


def start(m, x):
    a = torch.outer(torch.arange(x.shape[1], device=x.device).float(), m.freq)
    rope = a.cos(), a.sin()
    return m.blocks[0](m.embed(x), rope), rope


def readout(m, h, rope):
    return m.head(m.blocks[-1](h, rope))


def step(m, h, base, rope, i, active, cache=None, refresh=None):
    # No depth embedding, reinjection or intermediate residual changes after exit.
    keep = active[..., None]
    h = torch.where(keep, h + m.gate * base + m.depth[i], h)
    for j, block in enumerate(m.blocks[1:-1]):
        y = (
            block(h, rope)
            if cache is None
            else cached(block, h, rope, cache, j, refresh)
        )
        h = torch.where(keep, y, h)
    return h


def cached(block, h, rope, cache, j, refresh):
    # Sparse K/V projection only. Q, SDPA and MLP remain dense for this quality test.
    b, t, d = h.shape
    x = block.pre(h)
    wq, wkv = block.qkv.weight.split([d, 2 * block.k * block.s])
    q = F.linear(x, wq).view(b, t, block.h, block.s).transpose(1, 2)
    if j not in cache:
        cache[j] = x.new_empty(b, t, 2 * block.k * block.s, dtype=q.dtype)
    cache[j][refresh] = F.linear(x[refresh], wkv)
    k, v = cache[j].view(b, t, 2 * block.k, block.s).transpose(1, 2).chunk(2, 1)
    cos, sin = rope

    def rotate(z):
        a, r = z.float().chunk(2, -1)
        return torch.cat([a * cos - r * sin, r * cos + a * sin], -1).to(v.dtype)

    q, k = rotate(block.qn(q)), rotate(block.kn(k))
    k, v = [z.repeat_interleave(block.h // block.k, dim=1) for z in (k, v)]
    a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    h = h + block.out(a.transpose(1, 2).reshape(b, t, d))
    u, v = block.up(block.mid(h)).chunk(2, -1)
    return h + block.down(F.silu(u) * v)


def gate(d):
    return nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, 1))


def ce(logits, y):
    return F.cross_entropy(
        logits.flatten(0, 1).float(), y.flatten(), reduction="none"
    ).view_as(y)


@torch.no_grad()
def teacher(m, x, y):
    base, rope = start(m, x)
    h = base
    states = []
    losses = [ce(readout(m, h, rope), y)]
    for i in range(4):
        h = step(m, h, base, rope, i, torch.ones_like(x, dtype=torch.bool))
        losses.append(ce(readout(m, h, rope), y))
        if i < 3:
            states.append(h.detach())
    losses = torch.stack(losses)
    # CE0 is an auxiliary readout through the same last block before any shared pass.
    gain = (losses[:-1] - losses[1:]).clamp_min(0).detach()
    return torch.stack(states), torch.sigmoid((gain - 0.15) / 0.075), losses


def quota(raw, eligible, n, total):
    # A streaming counter, implemented by causal prefix sums. No sort across test tokens.
    yes = (raw & eligible).long()
    no = ((~raw) & eligible).long()
    full = (yes.cumsum(1) - yes) >= n
    must = (no.cumsum(1) - no) >= total - n
    return eligible & ~full & (raw | must)


@torch.no_grad()
def run(m, x, policy, limits=None, thresholds=(), use_cache=False, trace=False):
    base, rope = start(m, x)
    h = base
    active = previous = torch.ones_like(x, dtype=torch.bool)
    depth = torch.zeros_like(x)
    cache = {} if use_cache else None
    scores = []
    for i in range(4):
        h = step(m, h, base, rope, i, active, cache, previous)
        depth += active.long()
        if i == 3:
            break
        previous = active
        if isinstance(policy, torch.Tensor):
            active = policy > i + 1
        else:
            if policy == "margin":
                if i == 0:
                    pair = readout(m, h, rope).float().topk(2).values
                    score = pair[..., 1] - pair[..., 0]
            else:
                with torch.autocast(device_type=x.device.type, enabled=False):
                    score = policy(h.float()).squeeze(-1)
            scores.append(score)
            if i == len(thresholds):  # calibration only
                return score, active
            active = quota(
                score > thresholds[i], active, limits[i], T if i == 0 else limits[i - 1]
            )
    logits = readout(m, h, rope)
    return (logits, depth, scores) if trace else (logits, depth)


@torch.no_grad()
def check(m, x, y, amp=False):
    pattern = 1 + (torch.arange(x.numel(), device=x.device).reshape_as(x) * 7 % 3)
    with torch.autocast(x.device.type, dtype=torch.float16, enabled=amp):
        a, d = run(m, x, pattern)
        b, e = run(m, x, pattern, use_cache=True)
        assert torch.equal(d, pattern) and torch.equal(e, d)
        gap = (a.float() - b.float()).abs().max().item()
        ca, cb = [ce(z, y).mean().item() for z in (a, b)]
        assert gap < (0.08 if amp else 0.001) and abs(ca - cb) < (
            0.001 if amp else 1e-5
        ), (gap, ca, cb)
        diffs = []
        for k in range(1, 5):
            m.loops = k
            out, _ = run(m, x, torch.full_like(x, k))
            ref = m(x)
            torch.testing.assert_close(out, ref, rtol=0, atol=0)
            diffs.append((out - ref).abs().max().item())
    return dict(
        max_logit_error=gap,
        ce_mask=ca,
        ce_cached=cb,
        fixed_errors=diffs,
        n=x.numel(),
        counts=torch.bincount(d.flatten(), minlength=5).tolist()[1:],
    )


@torch.no_grad()
def prefix(m, x, policy, limits, thresholds):
    n = x.shape[1] // 2
    z = x.clone()
    z[:, n:] = (z[:, n:] + 19) % m.config.vocab_size
    a, d, s = run(m, x, policy, limits, thresholds, trace=True)
    b, e, t = run(m, z, policy, limits, thresholds, trace=True)
    for u, v in [(a, b), (d, e), *zip(s, t)]:
        assert torch.equal(u[:, :n], v[:, :n])
    return dict(prefix=n, max_logit_error=0, decision_changes=0, score_changes=0)
