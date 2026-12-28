import json
import re
import unicodedata
from pathlib import Path

BENCH = Path(__file__).with_name("dialectics.jsonl")


def normalize(s):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", s).casefold()))


class Holdout:
    """Reject a verbatim scenario or a distinctive fragment from any gold answer."""

    def __init__(self, path=BENCH):
        self.spans = set()
        for line in path.read_text().splitlines():
            row = json.loads(line)
            for s in [row["scenario"], row["options"][row["answer"]]]:
                words = normalize(s).split()
                self.spans.add(" ".join(words[: min(len(words), 12)]))
        if not self.spans:
            raise ValueError("Empty benchmark")

    def overlaps(self, text):
        s = normalize(text)
        return any(span in s for span in self.spans)
