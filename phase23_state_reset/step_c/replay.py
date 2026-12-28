"""Check predictions and halting counts after moving the frozen gates to CUDA."""

import argparse
import json

import numpy as np
import torch

from local_gate import CKPT, OUT, digest, load, rollout


@torch.inference_mode()
def replay(device):
    manifest = json.loads((OUT / "locked.json").read_text())
    for key, row in manifest["runs"].items():
        name, seed = key.split("-")
        path = CKPT / f"{key}.pt"
        assert digest(path) == row["checkpoint_sha256"]
        model, gate, tau = load(path, device)
        for split in ("test", "short1", "short2", "ood5"):
            with np.load(OUT / f"{split}-{seed}.npz") as data:
                x = torch.from_numpy(data["x"][:256]).to(device)
                logits, k = rollout(model, x, gate, tau)
                errors = (
                    logits.argmax(-1).cpu().numpy() != data[name + "_pred"][:256]
                ).sum()
                changed = (k.cpu().numpy() != data[name + "_k"][:256]).sum()
                print(
                    key,
                    split,
                    "prediction mismatches",
                    errors,
                    "token K mismatches",
                    changed,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    torch.set_num_threads(2)
    replay(parser.parse_args().device)
