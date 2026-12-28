"""Accept explicitly licensed English conversation JSONL and emit assistant-only targets."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from .holdout import Holdout, normalize

LICENSES = {
    "CC0-1.0",
    "CC-BY-4.0",
    "CC-BY-SA-4.0",
    "Apache-2.0",
    "MIT",
    "PDM-1.0",
    "ODC-By-1.0",
}


def process(paths, out, tok=None, max_tokens=2048):
    out.mkdir(parents=True, exist_ok=False)
    seen = set()
    guard = Holdout()
    stats = Counter()
    with (
        (out / "train.jsonl").open("w") as train,
        (out / "validation.jsonl").open("w") as val,
    ):
        for path in paths:
            with path.open() as f:
                for line in f:
                    row = json.loads(line)
                    if (
                        row.get("license") not in LICENSES
                        or not row.get("source")
                        or row.get("language") != "en"
                    ):
                        stats["provenance_or_language"] += 1
                        continue
                    messages = row.get("messages") or [
                        {"role": "user", "content": row.get("prompt", "")},
                        {"role": "assistant", "content": row.get("response", "")},
                    ]
                    if messages[0]["role"] == "system":
                        turns = messages[1:]
                    else:
                        turns = messages
                    if (
                        not turns
                        or len(turns) % 2
                        or any(
                            m["role"] != ("user", "assistant")[i % 2]
                            for i, m in enumerate(turns)
                        )
                    ):
                        stats["bad_roles"] += 1
                        continue
                    clean = [
                        {"role": m["role"], "content": " ".join(m["content"].split())}
                        for m in messages
                    ]
                    if any(
                        len(m["content"].split())
                        < (24 if m["role"] == "assistant" else 4)
                        or re.search(
                            r"<eos>|\[deleted\]|\[removed\]|https?://|\ufffd|(?:\b(\w+)\s+)(?:\1\s+){4}",
                            m["content"],
                            re.IGNORECASE,
                        )
                        or len(set(normalize(m["content"]).split()))
                        < 0.25 * len(m["content"].split())
                        or len(re.findall("[a-zA-Z]", m["content"]))
                        < 0.5 * len(m["content"])
                        for m in clean
                    ):
                        stats["quality"] += 1
                        continue
                    if guard.overlaps(" ".join(m["content"] for m in clean)):
                        stats["holdout"] += 1
                        continue
                    key = normalize(turns[0]["content"])
                    if key in seen:
                        stats["duplicate_prompt"] += 1
                        continue
                    record = {
                        "messages": clean,
                        "source": row["source"],
                        "license": row["license"],
                        "attribution": row.get("attribution", ""),
                    }
                    if tok:
                        ids, labels = [], []
                        for m in clean:
                            prefix = tok.encode(
                                m["role"].title() + ": ", add_special_tokens=False
                            ).ids
                            body = tok.encode(
                                m["content"], add_special_tokens=False
                            ).ids + [0]
                            ids += prefix + body
                            labels += [-100] * len(prefix) + (
                                body if m["role"] == "assistant" else [-100] * len(body)
                            )
                        if len(ids) > max_tokens:
                            stats["oversize"] += 1
                            continue
                        record.update(input_ids=ids, labels=labels)
                    seen.add(key)
                    split = (
                        "validation"
                        if int(hashlib.sha256(key.encode()).hexdigest(), 16) % 20 == 0
                        else "train"
                    )
                    print(
                        json.dumps(record), file=val if split == "validation" else train
                    )
                    stats[split] += 1
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--max-tokens", type=int, default=2048)
    a = p.parse_args()
    tok = None
    if a.tokenizer:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(a.tokenizer))
        if tok.token_to_id("<eos>") != 0:
            p.error("Expected <eos> id 0")
    print(process(a.inputs, a.out, tok, a.max_tokens))
