"""Readers that refuse input a lenient parser would quietly reinterpret.

Run files are read through these so that a duplicate JSON key, a repeated
CSV header, a ragged row or a non-finite JSON constant stops the read instead
of silently picking one answer, and so that floats round-trip exactly (the
gate's G2 and G5 limits are strict, and pandas' default float parser can
move a value across them).
"""

from __future__ import annotations

import csv
import gzip
import io
import json
from pathlib import Path
from typing import Any

import pandas as pd

GZIP_MAGIC = b"\x1f\x8b"


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _no_constant(name: str) -> Any:
    raise ValueError(f"non-finite JSON constant {name}")


def load_json_bytes(data: bytes, name: str = "JSON") -> Any:
    """Parse JSON, refusing duplicate keys and NaN or Infinity."""
    try:
        return json.loads(
            data,
            object_pairs_hook=_no_duplicates,
            parse_constant=_no_constant,
        )
    except ValueError as error:
        raise ValueError(f"{name}: {error}") from None


def load_json(path: Path) -> Any:
    return load_json_bytes(Path(path).read_bytes(), str(path))


def _text(data: bytes, name: str) -> str:
    if data.startswith(GZIP_MAGIC):
        try:
            data = gzip.decompress(data)
        except (OSError, EOFError) as error:
            raise ValueError(f"{name}: unreadable gzip: {error}") from None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"{name}: not UTF-8: {error}") from None


def check_csv_shape(text: str, name: str = "CSV") -> list[str]:
    """Return the header after checking it and every row's width."""
    rows = csv.reader(io.StringIO(text, newline=""))
    header = next(rows, None)
    if not header or any(not column.strip() for column in header):
        raise ValueError(f"{name}: missing or blank header")
    if len(set(header)) != len(header):
        repeated = sorted({c for c in header if header.count(c) > 1})
        raise ValueError(f"{name}: repeated columns {repeated}")
    for number, row in enumerate(rows, start=2):
        if len(row) != len(header):
            raise ValueError(
                f"{name}: row {number} has {len(row)} fields, "
                f"header has {len(header)}"
            )
    return header


def read_csv_bytes(
    data: bytes, name: str = "CSV", **kwargs: Any
) -> pd.DataFrame:
    """Read a CSV (gzipped or not) after checking its shape.

    Floats are parsed with ``float_precision="round_trip"`` so every value
    is the double that was written. ``usecols`` and other pandas options
    pass through.
    """
    text = _text(data, name)
    check_csv_shape(text, name)
    kwargs.setdefault("float_precision", "round_trip")
    return pd.read_csv(io.StringIO(text), **kwargs)


def read_csv(path: Path, **kwargs: Any) -> pd.DataFrame:
    return read_csv_bytes(Path(path).read_bytes(), str(path), **kwargs)
