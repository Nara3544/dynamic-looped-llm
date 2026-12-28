import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from src.model import LM, Config


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--prompt", default="What is truth?")
    p.add_argument("--tokens", type=int, default=64)
    a = p.parse_args()
    state = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    sig = state["signature"]
    model = LM(Config(**sig["config"])).eval()
    model.load_state_dict(state["model"])
    tok = Tokenizer.from_file(str(a.data / "tokenizer.json"))
    ids = tok.encode(a.prompt).ids or [0]
    for _ in range(a.tokens):
        logits = model(torch.tensor([ids[-sig["seq"] :]]))
        ids.append(logits[0, -1].argmax().item())
        if ids[-1] == 0:
            break
    print(tok.decode(ids))


if __name__ == "__main__":
    main()
