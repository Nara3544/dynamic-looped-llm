"""Multiple choice likelihood, blind rationale export and independent rubric aggregation."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .holdout import BENCH

TASKS = {
    "Claim": "State the best supported claim.",
    "Counterargument": "Give the strongest objection to the inference.",
    "Rebuttal": "Reply to the objection while defending the stated view.",
    "Contradiction": "Identify the assertion that contradicts the stated position.",
}


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def prompt(q):
    return q["scenario"] + "\n" + TASKS[q["task"]] + "\nAnswer:"


def score(items, predictions, ratings=None):
    def index(rows):
        lookup = {p["id"]: p for p in rows}
        if len(lookup) != len(rows) or lookup.keys() != {q["id"] for q in items}:
            raise ValueError("Missing, duplicate or unknown IDs")
        return lookup

    pred = index(predictions)
    rating = index(ratings) if ratings is not None else None
    buckets = defaultdict(list)
    for q in items:
        p = pred[q["id"]]
        if type(p["choice"]) is not int or p["choice"] not in range(3):
            raise ValueError("choice must be a zero-based integer")
        hit = int(p["choice"] == q["answer"])
        row = {"accuracy": hit}
        if rating is not None:
            r = rating[q["id"]]
            marks = [r[k] for k in ["criterion_1", "criterion_2", "coherence"]]
            if (
                any(type(x) is not int or x not in [0, 1, 2] for x in marks)
                or not p.get("rationale", "").strip()
            ):
                raise ValueError(
                    "Require a rationale and three integer ratings from 0 to 2"
                )
            row.update(
                rubric_6=sum(marks),
                joint_pass=int(hit and min(marks) > 0 and sum(marks) >= 5),
            )
        for key in ("overall", q["task"], q["domain"]):
            buckets[key].append(row)
    return {
        k: dict(n=len(rows), **{m: mean(x[m] for x in rows) for m in rows[0]})
        for k, rows in buckets.items()
    }


def predict(items, ckpt, tokenizer, device, k, generate):
    import torch
    from tokenizers import Tokenizer

    from model_100m import MODELS, Config
    from train_section import sha

    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    signature = state["signature"]
    if signature.get("tokenizer") != sha(tokenizer):
        raise ValueError("Tokenizer mismatch")
    variant = signature.get("variant", "looped")
    if variant == "dense":
        k = 1
    model = MODELS[variant](Config(**signature["config"]))
    model.load_state_dict(state["model"])
    del state
    model.to(device).eval()
    tok = Tokenizer.from_file(str(tokenizer))
    with torch.inference_mode():
        for q in items:
            prefix = tok.encode(prompt(q)).ids
            scores = []
            for candidate in q["options"]:
                tail = tok.encode(" " + candidate).ids
                z = torch.tensor([prefix + tail], device=device)
                logits = model(z[:, :-1], k=k)[:, -len(tail) :]
                scores.append(
                    -torch.nn.functional.cross_entropy(
                        logits[0], z[0, -len(tail) :]
                    ).item()
                )
            if not all(map(math.isfinite, scores)):
                raise ValueError("Nonfinite scores")
            choice = max(range(3), key=scores.__getitem__)
            entry = {"id": q["id"], "choice": choice, "mean_logp": scores}
            if generate:
                seed = tok.encode(
                    prompt(q) + " " + q["options"][choice] + "\nReason:"
                ).ids
                continuation = []
                for _ in range(generate):
                    idx = (
                        model(torch.tensor([seed + continuation], device=device), k=k)[
                            0, -1
                        ]
                        .argmax()
                        .item()
                    )
                    if not idx:
                        break
                    continuation.append(idx)
                entry["rationale"] = tok.decode(continuation)
            yield entry


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--checkpoint", type=Path)
    g.add_argument("--predictions", type=Path)
    g.add_argument("--blind", action="store_true")
    p.add_argument("--ratings", type=Path)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--generate", type=int, default=0)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    items = read(BENCH)
    if a.blind:
        rows = [
            {"id": q["id"], "prompt": prompt(q), "options": q["options"]} for q in items
        ]
    elif a.checkpoint:
        if not a.tokenizer:
            p.error("Supply --tokenizer")
        rows = list(
            predict(items, a.checkpoint, a.tokenizer, a.device, a.k, a.generate)
        )
    else:
        rows = read(a.predictions)
    if a.out:
        with a.out.open("x") as f:
            for row in rows:
                print(json.dumps(row), file=f)
    elif a.blind:
        p.error("Supply --out")
    if not a.blind:
        print(
            json.dumps(
                score(items, rows, read(a.ratings) if a.ratings else None), indent=2
            )
        )


if __name__ == "__main__":
    main()
