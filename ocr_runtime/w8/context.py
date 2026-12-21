import hashlib

from pathlib import Path

import pandas as pd


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            value.update(block)
    return value.hexdigest()


def header(path):
    try:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False, nrows=0)
    except UnicodeDecodeError:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False, nrows=0, encoding="cp1252")
    return tuple(str(c).strip() for c in frame.columns)

