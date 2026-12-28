"""Lossless modulo-five operation semantics, with a question token at the end."""

from prefix import labels
from tasks import ID


def pack(x):
    seq = [x[0]]
    for a, b in zip(x[1:-1:2], x[2:-1:2]):
        d = b - 64
        seq.append(d + 4 if a == ID["if0"] else 5 - d if a == ID["-"] else d)
    return seq + [x[-1]]


def targets(x, y):
    aux = labels(x, y)
    return [-100] + aux[2:-1:2] + [y]
