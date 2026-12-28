"""Train a single static baseline with the identical protocol in a separate MPS process."""
import sys

import torch

from train import SEEDS, split, trace, train

if __name__ == "__main__":
    seed = int(sys.argv[1])
    assert seed in SEEDS and torch.backends.mps.is_available()
    torch.set_num_threads(2)
    data = {
        k: (
            torch.tensor(split(k, True), device="mps"),
            torch.tensor([trace(x)[0] for x in split(k, True)], device="mps"),
        )
        for k in range(1, 5)
    }
    train("Dense", seed, data)
