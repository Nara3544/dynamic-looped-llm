"""Compare fixed and dynamic checkpoints on frozen validation data before final testing."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from model_100m import MODELS, Config
from train_section import batch, sha


@torch.inference_mode()
def validate(path, root, device="cpu", depths=(2,)):
    state = torch.load(path, map_location="cpu", weights_only=True)
    sig = state["signature"]
    if sha(root / "manifest.json") != sig["data"]:
        raise ValueError("Incompatible validation data")
    variant = sig.get("variant", "looped")
    if variant == "dense":
        depths = (1,)
    model = MODELS[variant](Config(**sig["config"]))
    model.load_state_dict(state["model"])
    model.to(device).eval()
    del state
    seq = sig["seq"]
    rows = []
    for group, info in json.loads((root / "manifest.json").read_text())[
        "validation"
    ].items():
        file = root / f"val_{group}.bin"
        if sha(file) != info["sha256"]:
            raise ValueError("Corrupt validation data")
        ids = np.fromfile(file, dtype="<u2")
        for k in depths:
            loss = 0.0
            for start in range(0, len(ids), seq):
                n = min(seq, len(ids) - start)
                x, y = batch(ids, start, n, seq, seq, device)
                loss += model(x, y, k=k).item() * n
            ce = loss / len(ids)
            rows.append(
                {"group": group, "k": k, "n": len(ids), "ce": ce, "ppl": math.exp(ce)}
            )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--k", type=int, nargs="+", default=[2])
    a = p.parse_args()
    print(json.dumps(validate(a.checkpoint, a.data, a.device, a.k), indent=2))
