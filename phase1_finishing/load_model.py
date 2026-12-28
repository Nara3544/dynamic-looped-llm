"""Load one of the V6 model files for evaluation at a chosen depth."""
import torch

from phase1_finishing.branch import expand
from src.model import LM, Config


def load(path, k=2, device="cpu"):
    if k not in (1, 2, 3, 4):
        raise ValueError("K must be 1 to 4")
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = LM(Config(**state["signature"]["config"]))
    if state["signature"]["depth_rows"] == 4:
        expand(model)
    model.load_state_dict(state["model"], strict=True)
    if len(model.depth) == 2 and k > 2:
        expand(model)
    model.loops = k
    return model.to(device).eval()
