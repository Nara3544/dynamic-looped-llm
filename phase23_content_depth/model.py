"""Reuse the original VariableLooped and Step C gate. Only the vocabulary changes."""

import torch
from torch import nn

from phase23_content_depth.tasks import VOCAB
from phase23_state_reset.step_c import local_gate as prior


class VariableLooped(prior.sr.VariableLooped):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(len(VOCAB), 64)
        nn.init.normal_(self.embed.weight, std=0.35)


def save(model, path):
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, path)


def load(path, cls=VariableLooped, device="mps"):
    model = cls()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(device).eval().requires_grad_(False)
