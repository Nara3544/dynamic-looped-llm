"""Build deterministic uint16 target streams. Network access only for missing general.jsonl."""

import argparse
import hashlib
import itertools
import json
import random
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from phil_eval.holdout import BENCH, Holdout


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source(root, name):
    path = root / (name + ".jsonl")
    if name == "general" and not path.exists():
        from datasets import load_dataset

        yield from load_dataset(
            "HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True
        )
    else:
        with path.open() as f:
            for line in f:
                yield json.loads(line)


def unique(rows, seen, guard, stats):
    for row in rows:
        raw = row["text"]
        raw = re.split(r"(?im)^\*{3} START OF .*?\*{3}", raw)[-1]
        raw = re.split(r"(?im)^\*{3} END OF .*?\*{3}", raw)[0]
        s = " ".join(raw.split())
        if (
            len(s) < 150
            or row.get("language", "en") not in ("en", "English")
            or "<eos>" in s
        ):
            stats["filtered"] += 1
            continue
        h = hashlib.sha256(s.casefold().encode()).digest()
        if h in seen:
            stats["duplicates"] += 1
            continue
        if guard.overlaps(s):
            stats["holdout_hits"] += 1
            continue
        seen.add(h)
        stats["accepted"] += 1
        yield s


def tokenizer(path, streams, vocab):
    if path:
        tok = Tokenizer.from_file(str(path))
    else:
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        samples = []
        for name in streams:
            docs = []
            chars = 0
            for doc in streams[name]:
                docs.append(doc)
                chars += len(doc)
                if chars >= 8_000_000:
                    break
            streams[name] = itertools.chain(docs, streams[name])
            samples.extend(docs)
        tok.train_from_iterator(
            samples,
            trainers.BpeTrainer(
                vocab_size=vocab,
                initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                special_tokens=["<eos>"],
                show_progress=False,
            ),
        )
    if tok.get_vocab_size() != vocab or tok.token_to_id("<eos>") != 0:
        raise ValueError("Need a compatible BPE or more diverse text")
    return tok


def encode(tok, docs):
    docs = iter(docs)
    while batch := list(itertools.islice(docs, 16)):
        for item in tok.encode_batch(batch, add_special_tokens=False):
            yield np.asarray(item.ids + [0], dtype="<u2")


def replay(docs, limit, block, rng, min_unique, name, stats):
    chunks = []
    n = 0
    for ids in docs:
        ids = ids[: limit - n]
        chunks.extend(ids[i : i + block] for i in range(0, len(ids), block))
        n += len(ids)
        if n == limit:
            break
    if n < min_unique:
        raise ValueError(
            f"{name}: only {n} source tokens, need {min_unique} for replay cap"
        )
    stats[name]["pool_tokens"] = n
    stats[name]["passes"] = limit / n
    while True:
        rng.shuffle(chunks)
        yield from chunks


class Reader:
    def __init__(self, docs):
        self.docs = iter(docs)
        self.rest = np.empty(0, dtype="<u2")

    def take(self, n):
        buf = np.empty(n, dtype="<u2")
        pos = 0
        while pos < n:
            if not len(self.rest):
                self.rest = next(self.docs, None)
                if self.rest is None:
                    raise ValueError("Insufficient unique general data")
            size = min(n - pos, len(self.rest))
            buf[pos : pos + size] = self.rest[:size]
            self.rest = self.rest[size:]
            pos += size
        return buf


def quotas_for(window, modern_pct, classic_pct):
    modern, classic = [
        window * Fraction(str(x)) / 100 for x in (modern_pct, classic_pct)
    ]
    if min(modern, classic) < 0 or modern + classic > window:
        raise ValueError("Invalid philosophy percentages")
    if modern.denominator != 1 or classic.denominator != 1:
        raise ValueError("Choose a window giving whole token quotas")
    return {
        "modern_phil": int(modern),
        "classic_phil": int(classic),
        "general": int(window - modern - classic),
    }


def build(
    root,
    out,
    size=200_000_000,
    window=1_000_000,
    block=2048,
    seed=42,
    vocab=16384,
    path=None,
    max_passes=10,
    val_tokens=65536,
    num_shards=5,
    branch_after=None,
    modern_pct=3.5,
    classic_pct=1.5,
    finish_from=None,
    finish_modern_pct=None,
    finish_classic_pct=None,
):
    if branch_after is None:
        branch_after = min(8, num_shards - 1)
    if finish_from is None:
        finish_from = branch_after + 1
    if (
        min(size, window, block, max_passes, num_shards, val_tokens) <= 0
        or not 0 <= branch_after < num_shards
        or not 1 <= finish_from <= num_shards
        or size % (2 * window)
        or not 257 <= vocab <= 65536
    ):
        raise ValueError(
            "Invalid shard plan: check branch, finish, even windows per shard and vocabulary"
        )
    quotas = quotas_for(window, modern_pct, classic_pct)
    finish = quotas_for(
        window,
        modern_pct if finish_modern_pct is None else finish_modern_pct,
        classic_pct if finish_classic_pct is None else finish_classic_pct,
    )
    plan = [quotas if i < finish_from else finish for i in range(1, num_shards + 1)]
    out.mkdir(parents=True, exist_ok=False)
    rng = random.Random(seed)
    seen = set()
    guard = Holdout()
    stats = {k: Counter() for k in quotas}
    streams = {k: unique(source(root, k), seen, guard, stats[k]) for k in quotas}
    # Reserve whole documents before training the tokenizer. Discard unused suffixes.
    held = {}
    for name, stream in streams.items():
        docs = []
        target = min(val_tokens, size // 20)
        chars = 0
        while chars < target * 5:
            doc = next(stream, None)
            if doc is None:
                raise ValueError(f"Insufficient {name} documents for validation")
            docs.append(doc)
            chars += len(doc)
        held[name] = docs
    tok = tokenizer(path, streams, vocab)
    validation = {}
    for name, docs in held.items():
        ids = np.concatenate(list(encode(tok, docs)))[:target]
        file = out / f"val_{name}.bin"
        ids.tofile(file)
        validation[name] = {"tokens": len(ids), "sha256": sha(file)}
    tok.save(str(out / "tokenizer.json"))
    readers = {}
    for name in quotas:
        docs = encode(tok, streams[name])
        if name != "general":
            limit = (size // window) * sum(mix[name] for mix in plan)
            docs = replay(
                docs,
                limit,
                block,
                rng,
                (limit + max_passes - 1) // max_passes,
                name,
                stats,
            )
        readers[name] = Reader(docs)
    meta = {
        "shard_tokens": size,
        "vocab_size": vocab,
        "eos": 0,
        "seed": seed,
        "window": window,
        "block": block,
        "per_window": quotas,
        "branch_after": branch_after,
        "finish_from": finish_from,
        "tokenizer": sha(out / "tokenizer.json"),
        "holdout": sha(BENCH),
        "shards": [],
        "validation": validation,
        "sources": stats,
    }
    for i, mix in enumerate(plan, 1):
        file = out / f"section{i}.bin"
        with file.open("wb") as f:
            for _ in range(size // window):
                chunks = []
                for name, count in mix.items():
                    ids = readers[name].take(count)
                    chunks.extend(ids[j : j + block] for j in range(0, count, block))
                rng.shuffle(chunks)
                np.concatenate(chunks).tofile(f)
        if file.stat().st_size != 2 * size:
            raise RuntimeError("Short write")
        meta["shards"].append(
            {"name": file.name, "sha256": sha(file), "per_window": mix}
        )
        print(file, flush=True)
    (out / "manifest.json").write_text(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-passes", type=int, default=10)
    p.add_argument("--shard-tokens", type=int, default=200_000_000)
    p.add_argument("--window", type=int, default=1_000_000)
    p.add_argument("--num-shards", type=int, default=5)
    p.add_argument(
        "--branch-after", type=int, help="number of shards before fixed/dynamic fork"
    )
    p.add_argument("--modern-pct", type=float, default=3.5)
    p.add_argument("--classic-pct", type=float, default=1.5)
    p.add_argument(
        "--finish-from",
        type=int,
        help="first 1-based finishing shard (default: after fork)",
    )
    p.add_argument("--finish-modern-pct", type=float)
    p.add_argument("--finish-classic-pct", type=float)
    a = p.parse_args()
    build(
        a.input_dir,
        a.out,
        a.shard_tokens,
        a.window,
        seed=a.seed,
        path=a.tokenizer,
        max_passes=a.max_passes,
        num_shards=a.num_shards,
        branch_after=a.branch_after,
        modern_pct=a.modern_pct,
        classic_pct=a.classic_pct,
        finish_from=a.finish_from,
        finish_modern_pct=a.finish_modern_pct,
        finish_classic_pct=a.finish_classic_pct,
    )
