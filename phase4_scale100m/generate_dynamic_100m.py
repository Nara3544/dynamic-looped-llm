"""B=1 greedy continuation from a frozen LoopedLM, tokenizer and matched policy.

Generation alone needs no training shards or validation binaries. The data
directory need only contain the original manifest.json and tokenizer.json.
"""

import argparse
import json
from pathlib import Path

import torch

from dynamic_100m import BudgetFeedback, DynamicKV
from dynamic_data_100m import BUDGETS, load_policy, precision
from infer_100m import load_model
from train_section import sha


@torch.inference_mode()
def generate(
    model, prompt, steps, halt, gate, cal, *, budget="1.50", fraction=1.0, stop_id=None
):
    """Yield each new ID and the depth of the input that predicted it.

    The first ID comes from prefill. The remaining inputs get their own quota.
    EOS stopping is optional because it requires reading every ID on the host.
    """
    if steps < 1 or prompt.ndim != 2 or prompt.size(0) != 1 or not prompt.size(1):
        raise ValueError("Choose a positive step count and one nonempty prompt")
    if budget not in BUDGETS:
        raise ValueError("Use a calibrated budget")
    n = prompt.size(1)
    engine = DynamicKV(
        model,
        n + steps - 1,
        halt=halt,
        gate=gate,
        threshold=cal["thresholds"][budget],
        target_k=float(budget),
        feedback=BudgetFeedback.from_calibration(cal),
        fraction=fraction,
    )
    engine.begin_window(n)
    x = prompt
    for i in range(steps):
        if i == 1:
            engine.begin_window(steps - 1)
        logits, depths = engine.push(x, last_only=True)
        x = logits.argmax(-1)
        yield x, depths[:, -1:]
        if stop_id is not None and x.item() == stop_id:
            break


def load_for_generation(checkpoint, policy, data, device):
    from tokenizers import Tokenizer

    digest = sha(checkpoint)
    m, sig = load_model(checkpoint, device)
    if digest != sha(checkpoint):
        raise ValueError("Checkpoint changed during loading")
    manifest = data / "manifest.json"
    if sha(manifest) != sig["data"]:
        raise ValueError("Incompatible data manifest")
    source = json.loads(manifest.read_text(encoding="utf-8"))
    tokfile = data / "tokenizer.json"
    if sha(tokfile) != source["tokenizer"]:
        raise ValueError("Tokenizer differs from the checkpoint manifest")
    tok = Tokenizer.from_file(str(tokfile))
    if (
        tok.get_vocab_size() != m.config.vocab_size
        or tok.token_to_id("<eos>") != source["eos"]
    ):
        raise ValueError("Tokenizer IDs do not match the model")
    meta = {"checkpoint_sha256": digest, "data_sha256": sig["data"], "seq": sig["seq"]}
    h, g, cal, fit = load_policy(policy, m, meta)
    m, h = precision(m, h)
    if str(m.embed.weight.dtype) != fit["dtype"]:
        raise ValueError("Use the dtype in which the policy was calibrated")
    return m, h, g, cal, tok


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--policy", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    p.add_argument("--prompt", required=True)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--budget", choices=BUDGETS, default="1.50")
    p.add_argument("--final-kv-fraction", type=float, default=1.0)
    p.add_argument("--stop-on-eos", action="store_true")
    a = p.parse_args(argv)
    if a.tokens < 1 or not 0 <= a.final_kv_fraction <= 1:
        p.error("Invalid continuation length or final KV fraction")
    m, h, g, cal, tok = load_for_generation(a.checkpoint, a.policy, a.data, a.device)
    eos = tok.token_to_id("<eos>")
    prompt = torch.tensor(
        [tok.encode(a.prompt, add_special_tokens=False).ids or [eos]],
        device=m.freq.device,
    )
    output = generate(
        m,
        prompt,
        a.tokens,
        h,
        g,
        cal,
        budget=a.budget,
        fraction=a.final_kv_fraction,
        stop_id=eos if a.stop_on_eos else None,
    )
    ids = torch.cat([v for v, _ in output], dim=1)[0].tolist()
    if a.stop_on_eos and ids[-1] == eos:
        ids.pop()
    print(tok.decode(ids, skip_special_tokens=False))
    return ids


if __name__ == "__main__":
    main()
