"""The headerless CSV format used on the boards.

One sample per line: the channel values as non-negative int32, then the label
(0 normal, 1 anomaly), comma separated, LF line endings, no header, no spaces.
On the board the label is stored in bit 127 of the 128-bit DDR row, which is
why the values must stay non-negative.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

INT31_MAX = 2**31 - 1


def write(path, values, labels) -> None:
    values = np.asarray(values)
    labels = np.asarray(labels)
    if values.min() < 0 or values.max() > INT31_MAX:
        raise ValueError(f"{path}: values must fit a non-negative int32, got {values.min()}..{values.max()}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="\n", encoding="ascii") as fh:
        for row, lab in zip(values, labels):
            fh.write(",".join(str(int(v)) for v in row) + f",{int(lab)}\n")


def read(path):
    """Return (values[n, channels], labels[n]) as int64 arrays."""
    a = np.loadtxt(path, delimiter=",", dtype=np.int64, ndmin=2)
    return a[:, :-1], a[:, -1]


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def same_bytes(a, b) -> bool:
    return Path(a).read_bytes() == Path(b).read_bytes()


def compare(a, b) -> str:
    """'IDENTICAL' (same bytes), 'SAME VALUES' (same rows and labels, different
    line endings or number formatting) or 'DIFFERENT'."""
    if same_bytes(a, b):
        return "IDENTICAL"
    va, la = read(a)
    vb, lb = read(b)
    if va.shape == vb.shape and np.array_equal(va, vb) and np.array_equal(la, lb):
        return "SAME VALUES (line endings or formatting differ)"
    return "DIFFERENT"


def describe(path) -> str:
    v, l = read(path)
    return (f"{Path(path).name}: {len(l):,} rows, {v.shape[1]} channels, "
            f"{int(l.sum()):,} positives ({100 * l.mean():.2f} %)")
