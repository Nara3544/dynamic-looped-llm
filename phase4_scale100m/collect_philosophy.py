"""Convert an English article stream and a curated directory of English classics into JSONL."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

TOPIC = re.compile(
    r"\b(?:philosoph(?:y|er|ers|ical)|metaphysics|epistemology|deontology|ontology|utilitarianism|existentialism|phenomenology|virtue ethics|normative ethics|consequentialism|confucianism|madhyamaka|daoism|aristotelian|kantian|platonism|stoicism|empiricism|rationalism|free will|moral realism|philosophy of mind)\b",
    re.IGNORECASE,
)


def articles(rows):
    for row in rows:
        text = row["text"]
        if row.get("language", "en") not in ("en", "English") or len(text) < 600:
            continue
        terms = Counter(t.casefold() for t in TOPIC.findall(text))
        if (TOPIC.search(row.get("title", "")) and sum(terms.values()) >= 2) or (
            len(terms) >= 2 and sum(terms.values()) >= 5
        ):
            yield {
                "language": "en",
                "text": text,
                "source": row.get("url", row.get("source", "")),
                "title": row.get("title", ""),
                "attribution": row.get("attribution", ""),
                "license": row.get("license", ""),
            }


def collect(out, modern, classic):
    out.mkdir(exist_ok=True, parents=True)
    with (out / "modern_phil.jsonl").open("x") as f, modern.open() as stream:
        for row in articles(json.loads(line) for line in stream):
            print(json.dumps(row, ensure_ascii=False), file=f)
    with (out / "classic_phil.jsonl").open("x") as f:
        for book in sorted(classic.rglob("*.txt")):
            print(
                json.dumps(
                    {
                        "text": book.read_text(encoding="utf-8-sig"),
                        "language": "en",
                        "source": str(book.relative_to(classic)),
                    },
                    ensure_ascii=False,
                ),
                file=f,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--articles", type=Path, required=True)
    p.add_argument("--classics", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    collect(a.out, a.articles, a.classics)
