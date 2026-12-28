"""Whitespace tokens. A > B means A implies B. Signed rules preserve polarity."""

import hashlib
import itertools
import random

NAMES = [f"n{i}" for i in range(64)]
VOCAB = NAMES + list("01234") + [">", "?", "+", "-", "both", "yes", "no", "if0"]
ID = {x: i for i, x in enumerate(VOCAB)}
LEVELS = {"chain": range(2, 7), "state": range(2, 7), "rules": range(1, 5)}
LIMIT = {"chain": 4, "state": 4, "rules": 3}


def candidate(task, k, r):
    if task == "state":
        # Arithmetic modulo five. if0 d adds d only when the state is zero.
        x = r.randrange(5)
        prompt = [str(x)]
        for _ in range(k):
            op = r.choice(["+", "-", "if0"])
            d = r.randrange(1, 5)
            prompt.extend([op, str(d)])
            x = (x + {"+": d, "-": -d, "if0": d if x == 0 else 0}[op]) % 5
        return prompt + ["?"], str(x), tuple(prompt)
    width = 2 if task == "chain" else 3
    nodes = r.sample(NAMES, width * (k + 1))
    paths = [nodes[i::width] for i in range(width)]
    edges = [(a, ">", b) for p in paths for a, b in itertools.pairwise(p)]
    facts = []
    if task == "chain":
        j = r.randrange(2)
        query = ["?", paths[0][0], paths[j][-1]]
        label = ["yes", "no"][j]
    else:
        # Paraconsistent forward chaining. Both signs can reach one target.
        facts = [(s, p[0]) for p, signs in zip(paths, ["+", "-", "+-"]) for s in signs]
        j = r.randrange(3)
        query = ["?", paths[j][-1]]
        label = ["+", "-", "both"][j]
    key = (sorted(facts), sorted(edges))
    r.shuffle(facts)
    r.shuffle(edges)
    return [v for row in facts + edges for v in row] + query, label, key


def dataset(task, k, split, n, seed=42):
    if k not in LEVELS[task] or split not in ("train", "val", "ood") or n < 1:
        raise ValueError((task, k, split, n))
    if (split == "ood") != (k > LIMIT[task]):
        raise ValueError("OOD levels are held out")
    r = random.Random(f"{seed}/{task}/{k}/{split}")
    seen = set()
    rows = []
    for _ in range(100 * n + 1000):
        prompt, label, key = candidate(task, k, r)
        digest = hashlib.sha256(repr(key).encode()).digest()
        if split != "ood" and (digest[0] < 51) != (split == "val"):
            continue
        if digest in seen:
            continue
        seen.add(digest)
        rows.append(([ID[t] for t in prompt], ID[label]))
        if len(rows) == n:
            return rows
    raise ValueError("Too many unique examples requested for this level")
