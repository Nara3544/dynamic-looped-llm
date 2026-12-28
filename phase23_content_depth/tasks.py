"""Six-token conditional state programs. A SET holds a mode and an 8-way state."""

import hashlib
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS = (42, 43, 44)
SIZES = {"train": 65536, "val": 8192, "test": 8192}
DATA_SEED = 20261230
N, OPS, T = 8, 8, 6
FIRST, QUERY = 2 * N, 2 * N + 2 * OPS
VOCAB = (
    [f"SET_{m}_{s}" for m in range(2) for s in range(N)]
    + [f"IF_{m}_PERM_{p}" for m in range(2) for p in range(OPS)]
    + ["?"]
)


def make_table():
    rng = np.random.default_rng(739)
    rows = []
    while len(rows) < 2 * OPS:
        p = rng.permutation(N)
        if np.all(p != np.arange(N)) and p.tolist() not in rows:
            rows.append(p.tolist())
    return np.array(rows)


TABLE = make_table()


def execute(x, ignore_guard=False):
    mode = x[:, :1] // N
    op = x[:, 1:-1] - FIRST
    fire = op // OPS == mode
    y = np.empty_like(x)
    y[:, 0] = x[:, 0] % N
    for i in range(4):
        y[:, i + 1] = np.where(
            fire[:, i] | ignore_guard, TABLE[op[:, i], y[:, i]], y[:, i]
        )
    y[:, -1] = y[:, -2]
    return y, fire.sum(1)


def splits():
    # Draw without replacement in each stratum. Pair d=1,3 by changing only mode.
    rng = np.random.default_rng(DATA_SEED)
    total = sum(SIZES.values()) // 4
    blocks = {}
    for d in (1, 2, 4):
        masks = np.array(
            [[i in active for i in range(4)] for active in combinations(range(4), d)]
        )
        code = rng.choice(2 * N * len(masks) * OPS**4, total, replace=False)
        p = code[:, None] // (OPS ** np.arange(4)) % OPS
        code //= OPS**4
        mask = masks[code % len(masks)]
        start = code // len(masks)
        bank = (start[:, None] // N) ^ (~mask).astype(np.int64)
        blocks[d] = np.column_stack(
            [start, FIRST + bank * OPS + p, np.full(total, QUERY)]
        )
    blocks[3] = blocks[1].copy()
    blocks[3][:, 0] ^= N
    out = {}
    offset = 0
    for key, size in SIZES.items():
        end = offset + size // 4
        x = np.vstack([blocks[d][offset:end] for d in range(1, 5)])[
            rng.permutation(size)
        ]
        out[key] = (x, *execute(x))
        offset = end
    return out


def audit(data):
    keys = {s: set(map(tuple, x.tolist())) for s, (x, _, _) in data.items()}
    return {
        "length": T,
        "set_position": 0,
        "operations": 4,
        "seed": DATA_SEED,
        "vocab": VOCAB,
        "table": TABLE.tolist(),
        "splits": {
            s: {
                "n": len(x),
                "unique": len(keys[s]),
                "depths": np.bincount(d)[1:].tolist(),
                "sha256": hashlib.sha256(x.tobytes()).hexdigest(),
            }
            for s, (x, _, d) in data.items()
        },
        "intersections": {
            a + "/" + b: len(keys[a] & keys[b]) for a, b in combinations(keys, 2)
        },
    }
