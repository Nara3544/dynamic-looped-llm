"""Optional offline causal teacher for the Branch D screen. Never used by decoding."""

import torch
from torch.nn import functional as F

from distill_gate_100m import ce
from dynamic_100m import second_input
from model_100m import rotate


def _private(block, h, own, public, rope, mask):
    """Past public memory + own private diagonal, with differentiable public KV."""
    b, t, d = h.shape
    q, own_kv = own.split((d, public.size(-1)), -1)
    q, pk, pv, sk, sv = (
        z.view(b, t, -1, block.s).transpose(1, 2)
        for z in (q, *public.chunk(2, -1), *own_kv.chunk(2, -1))
    )
    q, pk, sk = (rotate(a, rope) for a in (q, pk, sk))
    k = torch.cat((pk, sk), 2).repeat_interleave(block.h // block.k, 1)
    v = torch.cat((pv, sv), 2).repeat_interleave(block.h // block.k, 1)
    return block.finish(h, F.scaled_dot_product_attention(q, k, v, attn_mask=mask))


def counterfactual_logits(model, first, halt, w_shared, w_final):
    """Both private current actions at every position, holding past writes fixed."""
    base, z, rope = first
    n = z.size(1)
    mask = torch.cat(
        (
            torch.ones(n, n, dtype=torch.bool, device=z.device).tril(-1),
            torch.eye(n, dtype=torch.bool, device=z.device),
        ),
        -1,
    )
    stop = halt(base, z)
    deep = second_input(model, base, z)
    for j, block in enumerate(model.blocks[1:5]):
        qkv = block.qkv(block.pre(deep))
        public = stop.memory[:, :, j].lerp(
            qkv[..., z.size(-1) :], w_shared.unsqueeze(-1)
        )
        deep = _private(block, deep, qkv, public, rope, mask)
    last = model.blocks[-1]
    short = last if halt.last is None else halt.last
    qkv0 = short.qkv(short.pre(stop.exit))
    qkv1 = last.qkv(last.pre(deep))
    public = qkv0[..., z.size(-1) :].lerp(
        qkv1[..., z.size(-1) :], w_final.unsqueeze(-1)
    )
    a = _private(short, stop.exit, qkv0, public, rope, mask)
    b = _private(last, deep, qkv1, public, rope, mask)
    return F.linear(model.final(a) * halt.gain, model.embed.weight), F.linear(
        model.final(b), model.embed.weight
    )


def linearized_teacher(model, first, halt, y, active):
    """D is exact conditional on this prefix. The memory effects are local slopes.

    Only strictly subsequent queries see a write. A single VJP of the selected
    losses gives all positions' tail derivatives; these are not Shapley values.
    """
    with torch.enable_grad():
        sw = active.to(first[1].dtype).requires_grad_(True)
        cw = sw.detach().clone().requires_grad_(True)
        a, b = counterfactual_logits(model, first, halt, sw, cw)
        l0, l1 = ce(a, y), ce(b, y)
        direct = (l0 - l1).detach()
        tail_s, tail_c = torch.autograd.grad(
            torch.where(active, l1, l0).sum(), (sw, cw)
        )
    return direct, -tail_s, -tail_c
