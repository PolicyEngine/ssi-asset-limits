"""A finished run's receipt: digests of every file downstream code reads.

What this defends against (see README, "What the gate defends against"):
honest operational faults, such as a later partial rerun overwriting one
table, a resume across code revisions, two processes writing one run, or a
chunk replaced after the run finished. It does not defend against someone
who edits a run's files and rewrites this receipt to match; nothing that
only reads local files can tell such a forgery from a run.

The writers (the runner and the sensitivity splice) hold ``run_lock`` with
``exclusive=True`` for the whole run and call ``write_receipt`` last, after
every listed file is final. Readers (the admin checks, the gate and the
publisher) use ``open_run``: it takes a shared lock, checks the receipt
against the files, and returns the tables' bytes exactly as hashed, so no
consumer reopens a file after it was verified. Chunk files are HDF and are
read by path; they are hashed under the same lock, so read them inside the
``with`` block.

A run directory without a receipt is a legacy run (``LegacyRun``): its
tables may be read for diagnostics but it cannot approve or be published.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import stat
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import pandas as pd

from .strict_io import load_json_bytes, read_csv_bytes

SCHEMA = "ssi-asset-limits/run-receipt/1"
RECEIPT_FILE = "run_receipt.json"
LOCK_FILE = ".run.lock"
METADATA_FILE = "run_metadata.json"
TABLES = ("persons.csv.gz", "households.csv.gz", "persons_diagnostics.csv.gz")
FILES = (*TABLES, METADATA_FILE)
# None is the certified engine. The two sensitivity variants differ in
# where their chunks come from: a full resource-deeming run reruns the
# certified chunks; a restoration splices a repaired candidate chunk into
# a certified run and records both.
VARIANTS = (None, "resource_deeming", "restore_cps_social_security")
RESTORE = "restore_cps_social_security"
PACKAGE = Path(__file__).resolve().parent


class LegacyRun(ValueError):
    """The run directory has no receipt; it predates receipts."""


class RunBusy(RuntimeError):
    """Another process holds the run's lock."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_path(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def code_digest(package: Path = PACKAGE) -> str:
    """SHA-256 over the package's Python source, path by path.

    A worker reused on resume must have been computed by the same code. Any
    change to a ``.py`` file in the package changes this digest; commits
    that touch only documentation, tests or the page do not.
    """
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        relative = path.relative_to(package).as_posix()
        digest.update(relative.encode() + b"\0")
        digest.update(sha256_path(path)[0].encode() + b"\n")
    return digest.hexdigest()


def _flock(fd: int, run_dir: Path, *, exclusive: bool) -> None:
    mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    try:
        fcntl.flock(fd, mode | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RunBusy(
            f"{run_dir} is locked by another process. A process left over "
            "from an interrupted run may still be working. The lock "
            "clears when that process ends."
        ) from None


def require_held_lock(out_dir: Path, fd: int) -> None:
    """Check the inherited descriptor before a preparation or worker starts."""
    out_dir = Path(out_dir).resolve()
    for directory in (out_dir, *out_dir.parents):
        path = directory / LOCK_FILE
        try:
            lock = os.stat(path)
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(lock.st_mode) or not os.path.samestat(
            os.fstat(fd), lock
        ):
            raise ValueError(f"--lock-fd {fd} does not refer to {path}")
        # Reasserting the lock on the same open file description succeeds.
        _flock(fd, directory, exclusive=True)
        return
    raise ValueError(f"No {LOCK_FILE} in {out_dir} or its parents")


@contextmanager
def run_lock(run_dir: Path, *, exclusive: bool) -> Iterator[int | None]:
    """Take a nonblocking exclusive writer or shared reader lock.

    Writers pass the descriptor to children. Closing our copy leaves the
    flock in force until the last copy is closed.
    """
    path = Path(run_dir) / LOCK_FILE
    with ExitStack() as stack:
        if not path.exists():
            # Readers of older runs must not create a file. Serialize the
            # first writer with those readers, then recheck under the lock.
            directory = os.open(run_dir, os.O_RDONLY | os.O_DIRECTORY)
            stack.callback(os.close, directory)
            _flock(directory, run_dir, exclusive=exclusive)
            if not exclusive and not path.exists():
                yield None
                return
        flags = os.O_RDWR | os.O_CREAT if exclusive else os.O_RDONLY
        handle = os.open(path, flags, 0o644)
        stack.callback(os.close, handle)
        _flock(handle, run_dir, exclusive=exclusive)
        yield handle


def _write_atomic(path: Path, data: dict) -> None:
    stream = NamedTemporaryFile(mode="w", dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def expected_chunks(metadata: dict) -> list[str]:
    """The chunk paths a run's metadata says it read, by variant."""
    diagnostics = metadata.get("diagnostics")
    if not isinstance(diagnostics, dict):
        raise ValueError("run metadata has no diagnostics")
    variant = diagnostics.get("variant")
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    restore_fields = ("certified_chunk_paths", "repaired_chunk", "candidate")
    if variant == RESTORE:
        paths = diagnostics.get("certified_chunk_paths")
        repaired = diagnostics.get("repaired_chunk")
        if (
            not isinstance(paths, list)
            or not isinstance(repaired, str)
            or "chunk_paths" in diagnostics
        ):
            raise ValueError(
                "a restoration needs its certified and repaired chunks"
            )
        paths = [*paths, repaired]
    else:
        if any(key in diagnostics for key in restore_fields):
            raise ValueError(f"variant {variant!r} cannot carry splice fields")
        paths = diagnostics.get("chunk_paths")
    if (
        not isinstance(paths, list)
        or not paths
        or not all(isinstance(p, str) and p for p in paths)
        or len(set(paths)) != len(paths)
    ):
        raise ValueError("missing or duplicate chunk paths")
    return paths


def write_receipt(run_dir: Path) -> dict:
    """Record the run's final files; call last, holding the exclusive lock.

    The chunk list comes from ``run_metadata.json`` (``expected_chunks``),
    so the metadata must already be final.
    """
    run_dir = Path(run_dir)
    metadata = load_json_bytes(
        (run_dir / METADATA_FILE).read_bytes(), METADATA_FILE
    )
    files = {}
    for name in FILES:
        digest, size = sha256_path(run_dir / name)
        files[name] = {"sha256": digest, "bytes": size}
    chunks = []
    for path in expected_chunks(metadata):
        digest, size = sha256_path(Path(path))
        chunks.append({"path": path, "sha256": digest, "bytes": size})
    receipt = {
        "schema": SCHEMA,
        "variant": metadata["diagnostics"].get("variant"),
        "code_digest": code_digest(),
        "files": files,
        "chunks": chunks,
    }
    _write_atomic(run_dir / RECEIPT_FILE, receipt)
    return receipt


@dataclass(frozen=True)
class VerifiedRun:
    directory: Path
    receipt: dict
    metadata: dict
    data: dict[str, bytes] = field(repr=False)

    @property
    def variant(self) -> str | None:
        return self.receipt["variant"]

    @property
    def chunk_paths(self) -> list[Path]:
        return [Path(chunk["path"]) for chunk in self.receipt["chunks"]]

    def table(self, name: str, **kwargs: Any) -> pd.DataFrame:
        """A table parsed from the verified bytes (``strict_io`` rules)."""
        return read_csv_bytes(
            self.data[name], f"{self.directory}/{name}", **kwargs
        )


def _entry(value: Any, what: str) -> dict:
    if (
        not isinstance(value, dict)
        or set(value) - {"path"} != {"sha256", "bytes"}
        or not isinstance(value["sha256"], str)
        or len(value["sha256"]) != 64
        or not isinstance(value["bytes"], int)
        or isinstance(value["bytes"], bool)
        or value["bytes"] < 0
    ):
        raise ValueError(f"malformed receipt entry for {what}")
    return value


def _check_receipt(receipt: Any) -> dict:
    if not isinstance(receipt, dict) or set(receipt) != {
        "schema",
        "variant",
        "code_digest",
        "files",
        "chunks",
    }:
        raise ValueError("malformed run receipt")
    if receipt["schema"] != SCHEMA:
        raise ValueError(f"unknown receipt schema {receipt['schema']!r}")
    if receipt["variant"] not in VARIANTS:
        raise ValueError(f"unknown variant {receipt['variant']!r}")
    if not isinstance(receipt["files"], dict) or set(receipt["files"]) != set(
        FILES
    ):
        raise ValueError("the receipt must list exactly the run's files")
    for name, entry in receipt["files"].items():
        _entry(entry, name)
    chunks = receipt["chunks"]
    if not isinstance(chunks, list) or not chunks:
        raise ValueError("the receipt lists no chunks")
    for chunk in chunks:
        _entry(chunk, "a chunk")
        if not isinstance(chunk.get("path"), str) or not chunk["path"]:
            raise ValueError("a receipt chunk has no path")
    return receipt


def _verify_files(run_dir: Path, receipt: dict) -> dict[str, bytes]:
    data = {}
    for name, entry in receipt["files"].items():
        content = (run_dir / name).read_bytes()
        if (
            len(content) != entry["bytes"]
            or sha256_bytes(content) != entry["sha256"]
        ):
            raise ValueError(f"{run_dir / name} differs from the run receipt")
        data[name] = content
    return data


def _verify_chunks(receipt: dict, metadata: dict) -> None:
    if [chunk["path"] for chunk in receipt["chunks"]] != expected_chunks(
        metadata
    ):
        raise ValueError("the receipt's chunks differ from the run metadata")
    for chunk in receipt["chunks"]:
        path = Path(chunk["path"])
        if not path.is_file():
            raise ValueError(f"chunk {path} is missing")
        if sha256_path(path) != (chunk["sha256"], chunk["bytes"]):
            raise ValueError(f"chunk {path} differs from the run receipt")


@contextmanager
def open_run(run_dir: Path) -> Iterator[VerifiedRun]:
    """Verify a finished run under a shared lock and yield its bytes."""
    run_dir = Path(run_dir)
    with run_lock(run_dir, exclusive=False):
        path = run_dir / RECEIPT_FILE
        if not path.is_file():
            raise LegacyRun(f"{run_dir} has no {RECEIPT_FILE}")
        receipt = _check_receipt(load_json_bytes(path.read_bytes(), str(path)))
        data = _verify_files(run_dir, receipt)
        metadata = load_json_bytes(data[METADATA_FILE], METADATA_FILE)
        if (
            not isinstance(metadata, dict)
            or not isinstance(metadata.get("provenance"), dict)
            or not isinstance(metadata.get("diagnostics"), dict)
        ):
            raise ValueError("run metadata lacks provenance or diagnostics")
        if metadata["diagnostics"].get("variant") != receipt["variant"]:
            raise ValueError("the receipt and metadata disagree on variant")
        _verify_chunks(receipt, metadata)
        yield VerifiedRun(run_dir, receipt, metadata, data)
