"""Modulo-five state tracking. All split keys derive from model inputs."""

import itertools
import random
from functools import lru_cache

VOCAB = (
    tuple(map(str, range(5)))
    + tuple(f"{op}{d}" for op in ("+", "-", "if0") for d in range(1, 5))
    + ("?",)
)
OPS = tuple(range(5, 17))
Q = 17


def semantic(t):
    """Group (but never tokenize) congruent + and - operations together."""
    return 17 - t if 9 <= t <= 12 else t


def key(x):
    return (x[0], *map(semantic, x[1:-1]))


def trace(x):
    state = simple = x[0]
    fires = 0
    labels = [-100]
    for t in x[1:-1]:
        d = (t - 5) % 4 + 1
        if t >= 13:
            if state == 0:
                fires += 1
                state = d
        else:
            delta = d if t < 9 else -d
            state = (state + delta) % 5
            simple = (simple + delta) % 5
        labels.append(state)
    return labels + [state], simple, fires


def reserved():
    # 25% in each stratum of conditional vs unconditional operations.
    rng = random.Random(20261228)
    strata = [range(5, 9), range(13, 17)]
    return frozenset(
        pair
        for a, b in itertools.product(strata, repeat=2)
        for pair in zip(a, rng.sample(list(b), 4))
    )


HOLDOUT = reserved()


def held(x):
    return (semantic(x[1]), semantic(x[2])) in HOLDOUT


@lru_cache(None)
def split(k, train=False):
    assert (1 <= k <= 4) if train else (2 <= k <= 6)
    rng = random.Random(f"rigorous/{k}/{train}")
    if k <= 4:
        pool = [
            (s, *ops, Q)
            for ops in itertools.product(OPS, repeat=k)
            if k == 1 or held((0, *ops)) != train
            for s in range(5)
        ]
        if k == 4 and train:
            return rng.sample(pool, 50000)
        return pool
    rows = {}
    while len(rows) < 16384:
        x = (rng.randrange(5), *rng.choices(OPS, k=k), Q)
        if held(x):
            rows[x] = None
    return list(rows)


@lru_cache(None)
def matched():
    """Two orders per bag, five possible starts per order. No label filtering."""
    rng = random.Random(7331)
    used = {key(x) for x in split(6)}
    bags = itertools.product(
        range(5, 9),
        itertools.combinations_with_replacement(range(9, 13), 2),
        itertools.combinations_with_replacement(range(13, 17), 3),
    )
    groups = []
    for plus, minus, cond in bags:
        options = [
            ops
            for ops in sorted(set(itertools.permutations((plus, *minus, *cond))))
            if held((0, *ops)) and all(key((s, *ops, Q)) not in used for s in range(5))
        ]
        rng.shuffle(options)
        group = []
        for ops in options:
            block = [(s, *ops, Q) for s in range(5)]
            if any(key(x) in used for x in block):
                continue
            group += block
            used.update(map(key, block))
            if len(group) == 10:
                groups.append(group)
                break
    return groups


def audit():
    train = [x for k in range(1, 5) for x in split(k, True)]
    datasets = {
        "val": [x for k in range(2, 5) for x in split(k)],
        "ood": split(5) + split(6),
        "matched": list(itertools.chain.from_iterable(matched())),
    }
    sets = {"train": set(train), **{n: set(rows) for n, rows in datasets.items()}}
    assert len(sets["train"]) == len(train)
    assert all(len(sets[n]) == len(rows) for n, rows in datasets.items())
    full = {
        f"{a}/{b}": len(sets[a] & sets[b]) for a, b in itertools.combinations(sets, 2)
    }
    assert not any(full.values())
    canonical = {n: set(map(key, xs)) for n, xs in sets.items()}
    equivalent = {
        f"{a}/{b}": len(canonical[a] & canonical[b])
        for a, b in itertools.combinations(sets, 2)
    }
    assert not any(equivalent.values())
    prefix = {}
    for n, rows in datasets.items():
        prefix[n] = {}
        for d in range(1, 7):
            eligible = [x for x in rows if len(x) >= d + 2]
            if not eligible:
                continue
            seen = {x[: d + 1] for x in train if len(x) >= d + 2}
            prefix[n][d] = {
                "n": len(eligible),
                "hits": sum(x[: d + 1] in seen for x in eligible),
            }
            assert prefix[n][d]["hits"] == (len(eligible) if d == 1 else 0)
        assert all(held(x) for x in rows)
    return {
        "sizes": {n: len(xs) for n, xs in sets.items()},
        "train_by_k": {k: len(split(k, True)) for k in range(1, 5)},
        "full_hits": full,
        "equivalent_hits": equivalent,
        "prefix_vs_train": prefix,
        "held_pairs": sorted(HOLDOUT),
    }
