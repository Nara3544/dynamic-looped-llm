import argparse
import hashlib
import json
import random
import re
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SOURCES = ("general", "modern_phil", "classic_phil")
BOOKS = {
    1497: "republic",
    1656: "apology",
    1658: "phaedo",
    1600: "symposium",
    2680: "meditations",
    34901: "on liberty",
    11224: "utilitarianism",
    9662: "enquiry concerning human understanding",
    4705: "treatise of human nature",
    4280: "critique of pure reason",
    3207: "leviathan",
    4363: "beyond good and evil",
    1998: "thus spake zarathustra",
    8438: "ethics spinoza",
    1232: "the prince",
    59: "discourse on method",
}
TOPICS = [
    "Philosophy",
    "Epistemology",
    "Metaphysics",
    "Logic",
    "Ethics",
    "Ontology",
    "Aesthetics",
    "Philosophy of mind",
    "Philosophy of science",
    "Philosophy of language",
    "Political philosophy",
    "Analytic philosophy",
    "Existentialism",
    "Pragmatism",
    "Phenomenology (philosophy)",
    "Free will",
    "Consciousness",
    "Truth",
    "Knowledge",
    "Reason",
    "Moral realism",
    "Consequentialism",
    "Deontology",
    "Virtue ethics",
    "Mind–body problem",
    "Personal identity",
    "Causality",
    "Philosophical skepticism",
    "Rationalism",
    "Empiricism",
    "Idealism",
    "Materialism",
    "Dualism (philosophy of mind)",
    "Determinism",
    "Justice",
    "Utilitarianism",
    "Philosophy of mathematics",
    "Philosophy of religion",
    "Social philosophy",
    "Philosophy of time",
    "Critical theory",
    "Postmodernism",
    "Structuralism",
    "Hermeneutics",
    "Philosophy of history",
    "Philosophy of logic",
    "Philosophy of education",
    "Philosophy of law",
    "Philosophy of perception",
    "Meaning of life",
    "Ethics of artificial intelligence",
    "Applied ethics",
    "Normative ethics",
    "Metaethics",
    "Philosophy of physics",
    "Philosophy of biology",
    "Philosophy of technology",
    "Philosophy of action",
    "Philosophy of self",
    "Philosophy of space and time",
]


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def clean(s):
    s = s.replace("\r", "")
    s = re.split(r"(?im)^\s*\*{3}\s*START OF .*?\*{3}", s)[-1]
    s = re.split(r"(?im)^\s*\*{3}\s*END OF .*?\*{3}", s)[0]
    # Only strip a contents section if prose resumes within a bounded span.
    s = re.sub(
        r"(?im)^[ \t]*(?:table of )?contents[ \t]*\n[\s\S]{0,12000}?(?=^[^\n]{100,}|^(?:[^\n]{45,}\n){3})",
        "",
        s,
    )
    s = re.sub(r"(?m)^.*?\.{4,}\s*\d+\s*$|^[*_= -]+$", "", s)
    return " ".join(s.split())


def records(source, args):
    if args.dummy:
        rng = random.Random(args.seed + SOURCES.index(source))
        for i in range(100000):
            yield (
                str(i),
                source
                + " "
                + " ".join(f"idea{rng.randrange(9999999)}" for _ in range(512)),
            )
    elif args.input_dir:
        with (args.input_dir / (source + ".jsonl")).open() as f:
            for line in f:
                row = json.loads(line)
                yield row["work_id"], row["text"]
    elif source == "general":
        from datasets import load_dataset

        for row in load_dataset(
            "HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True
        ):
            yield row["url"].split("?")[0], row["text"]
    else:
        import requests
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry

        session = requests.Session()
        session.headers["User-Agent"] = args.user_agent
        session.mount(
            "https://",
            HTTPAdapter(
                max_retries=Retry(
                    total=4, backoff_factor=1, status_forcelist=[429, 502, 503, 504]
                )
            ),
        )
        if source == "classic_phil":
            for book, title in BOOKS.items():
                r = session.get(
                    f"https://www.gutenberg.org/cache/epub/{book}/pg{book}.txt",
                    timeout=60,
                )
                r.raise_for_status()
                yield title, r.content.decode("utf-8-sig")
        else:
            for title in TOPICS:
                r = session.get(
                    "https://en.wikipedia.org/w/api.php",
                    params={
                        "action": "query",
                        "prop": "extracts",
                        "explaintext": 1,
                        "format": "json",
                        "titles": title,
                        "redirects": 1,
                    },
                    timeout=60,
                )
                r.raise_for_status()
                page = next(iter(r.json()["query"]["pages"].values()))
                yield page["title"], page.get("extract", "").split("\n== See also")[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("data"))
    p.add_argument("--input-dir", type=Path)
    p.add_argument("--dummy", action="store_true")
    p.add_argument(
        "--user-agent", default="StageOnePhil/1.0 (educational language modeling)"
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--target-tokens", type=int, default=5000000)
    a = p.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    total = a.target_tokens
    quotas = [total * 90 // 100, total * 7 // 100]
    quotas.append(total - sum(quotas))
    seen, groups, splits = set(), {}, {}
    if total < 100:
        p.error("--target-tokens must be at least 100")
    manifest = {"seed": a.seed, "sources": {}}
    for src, quota in zip(SOURCES, quotas):
        docs = [[], []]
        group_ids = [set(), set()]
        sizes = [0, 0]
        for work, raw in records(src, a):
            s = clean(raw)
            key = digest(s.casefold())
            if len(s) < 100 or key in seen:
                continue
            seen.add(key)
            group = re.sub(r"\s+", " ", str(work).casefold()).strip()
            if a.dummy:
                group = src + group
            # Assign the first two independent groups to opposite splits.
            if group not in groups:
                groups[group] = (
                    0
                    if not docs[0]
                    else 1
                    if not docs[1]
                    else int(int(digest(str(a.seed) + group), 16) % 20 == 0)
                )
            v = groups[group]
            group_ids[v].add(digest(group))
            docs[v].append(s)
            sizes[v] += len(s)
            if (
                sizes[0] >= max(160000 if a.dummy else 0, quota * 6)
                and sizes[1] >= 10000
            ):
                break
        if not all(docs):
            raise ValueError(f"{src}: need at least two independent groups")
        splits[src] = docs
        manifest["sources"][src] = {
            "train_tokens": quota,
            "documents": list(map(len, docs)),
            "group_hashes": [sorted(ids) for ids in group_ids],
        }
        print(src, sizes, flush=True)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()

    def samples():
        for train, _ in splits.values():
            count = 0
            for s in train:
                yield s
                count += len(s)
                if count >= 8000000:
                    break

    tok.train_from_iterator(
        samples(),
        trainers.BpeTrainer(
            vocab_size=16384,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=["<eos>"],
            show_progress=False,
        ),
    )
    if tok.get_vocab_size() != 16384:
        raise ValueError("Need more varied training text for 16384 BPE entries")
    tok.save(str(out / "tokenizer.json"))
    rng = random.Random(a.seed)
    chunks = []
    for src, quota in zip(SOURCES, quotas):
        for v, docs in enumerate(splits[src]):
            rng.shuffle(docs)
            parts = []
            size = 0
            limit = 131072 if v else quota
            for s in docs:
                ids = np.asarray(tok.encode(s).ids + [0], dtype="<u2")
                parts.append(ids)
                size += len(ids)
                if size >= limit:
                    break
            ids = np.concatenate(parts)
            if v:
                ids[:limit].tofile(out / f"val_{src}.bin")
            else:
                if size < quota and src == "general" and not a.dummy:
                    raise ValueError("Insufficient unique general text")
                manifest["sources"][src]["available_encoded_tokens"] = size
                ids = np.resize(ids, quota)
                chunks.extend(ids[j : j + 4096] for j in range(0, quota, 4096))
    rng.shuffle(chunks)
    with (out / "train.bin").open("wb") as f:
        for part in chunks:
            part.tofile(f)
    for file in [out / "tokenizer.json", *out.glob("*.bin")]:
        manifest[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
