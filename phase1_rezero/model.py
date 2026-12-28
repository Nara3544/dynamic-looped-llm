"""B2_plus with two extra whole-pass residual scales. Indices are zero-based."""

import torch
from torch import nn
import torch.nn.functional as F
from src.model import LM, Config
from phase1_finishing.branch import build as v6_build, expand
from phase1_lm_gate.core import start, readout, step as masked_step

RUN = "B2_plus-300M-finishing-rezero"


def scaled(m, prev, proposed, i):
    return proposed if i < 2 else prev + m.alpha[i - 2] * (proposed - prev)


def step(m, h, base, rope, i, active, cache=None, refresh=None):
    proposal = masked_step(m, h, base, rope, i, active, cache, refresh)
    return scaled(m, h, proposal, i)


class ReZero(LM):
    def __init__(self, config):
        super().__init__(config)
        expand(self)
        self.alpha = nn.Parameter(torch.zeros(2))

    def loop(self, h, base, rope, i):
        y = h + self.gate * base + self.depth[i]
        for j in range(1, len(self.blocks) - 1):
            y = self.blocks[j](y, rope)
        return scaled(self, h, y, i)

    def forward(self, ids, targets=None):
        base, rope = start(self, ids)
        h = base
        for i in range(self.loops):
            h = self.loop(h, base, rope, i)
        logits = readout(self, h, rope)
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        # Keep the vector present in DDP even at K=1,2. Its gradient there is zero.
        return loss + 0.0 * self.alpha.sum() if self.loops < 3 else loss


def build(state, device):
    ref, opt = v6_build(state, "B", device)
    # Reuse the exact parameter objects already keyed by the loaded AdamW.
    with torch.device("meta"):
        m = ReZero(ref.config)
    for name, param in ref.named_parameters():
        parent, _, key = name.rpartition(".")
        setattr(m.get_submodule(parent), key, param)
    m.freq = ref.freq
    m.alpha = nn.Parameter(ref.depth.new_zeros(2))
    assert len(opt.param_groups) == 1
    assert all(
        p is q
        for p, q in zip(opt.param_groups[0]["params"], ref.parameters(), strict=True)
    )
    opt.param_groups[0]["params"].append(m.alpha)
    return m, opt, ref


@torch.no_grad()
def initial_check(m, ref, ids):
    errors = []
    for k in (1, 2, 3, 4):
        ref.loops = min(k, 2)
        m.loops = k
        a, b = m(ids), ref(ids)
        assert torch.equal(a, b) and torch.isfinite(a).all()
        errors.append((a - b).abs().max().item())
    base, rope = start(m, ids)
    h = base
    for i in range(4):
        y = m.loop(h, base, rope, i)
        if i >= 2:
            assert torch.equal(h, y)
        h = y
    return dict(max_logit_errors=errors, extra_hidden_identity=True)


def load(path, k=2, device="cpu"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert state["signature"]["branch"] == "C" and k in range(1, 5)
    model = ReZero(Config(**state["signature"]["config"]))
    model.load_state_dict(state["model"], strict=True)
    model.loops = k
    return model.to(device).eval()
