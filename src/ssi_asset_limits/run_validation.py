"""Reconcile worker and preparation metadata with a verified run receipt."""

from __future__ import annotations

import re
from pathlib import Path

from .microcosm_run import SCENARIOS, sha256_file, verified_bundle
from .run_receipt import RESTORE, TABLES, VerifiedRun

RESTORE_SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "ss_restore_sensitivity.py"
)


def _digest(value) -> bool:
    return isinstance(value, str) and bool(
        re.fullmatch(r"[0-9a-f]{64}", value)
    )


def verify_workers(run: VerifiedRun) -> tuple[str, str]:
    """Require one complete receipt per scenario on each worker input.

    open_run already checked ordered chunk paths and file contents. A
    restoration runs the unmodified engine on just the repaired chunk.
    """
    bundle = verified_bundle(run.metadata)
    diagnostics = run.metadata["diagnostics"]
    code = run.receipt["code_digest"]
    if not _digest(code) or any(
        record.get("code_digest", code) != code
        for record in (run.metadata["provenance"], diagnostics)
    ):
        raise ValueError("Inconsistent run code_digest")

    chunks = run.receipt["chunks"]
    variant = run.variant
    if variant == RESTORE:
        if len(chunks) < 2:
            raise ValueError("Missing certified chunks for restoration")
        candidate = diagnostics.get("candidate")
        if (
            not isinstance(candidate, dict)
            or candidate.get("code_digest") != code
            or not RESTORE_SCRIPT.is_file()
            or candidate.get("script_sha256") != sha256_file(RESTORE_SCRIPT)
        ):
            raise ValueError("Inconsistent restoration candidate code")
        chunks = chunks[-1:]
        variant = None
    else:
        if "code_digest" not in diagnostics:
            raise ValueError("Inconsistent preparation code_digest")
        prepared = diagnostics.get("chunks")
        if (
            not isinstance(prepared, list)
            or len(prepared) != len(chunks)
            or any(
                not isinstance(entry, dict)
                or entry.get("path") != chunk["path"]
                or entry.get("sha256") != chunk["sha256"]
                for entry, chunk in zip(prepared, chunks, strict=True)
            )
        ):
            raise ValueError("Prepared chunks disagree with the run receipt")

    source = diagnostics.get("variant_source_sha256")
    if (variant is None and source is not None) or (
        variant is not None and not _digest(source)
    ):
        raise ValueError("Invalid variant_source_sha256")
    pending = {
        (chunk["path"], scenario): chunk["sha256"]
        for chunk in chunks
        for scenario in SCENARIOS
    }
    for worker in diagnostics["workers"]:
        path, scenario = worker.get("chunk"), worker.get("scenario")
        if (
            not isinstance(path, str)
            or scenario not in SCENARIOS
            or (path, scenario) not in pending
            or worker.get("chunk_sha256") != pending.pop((path, scenario))
        ):
            raise ValueError("Inconsistent chunk or scenario receipt")
        if worker.get("code_digest") != code:
            raise ValueError("Inconsistent worker code_digest")
        if (
            worker.get("variant") != variant
            or worker.get("variant_source_sha256") != source
            or (run.variant and "variant_source_sha256" not in worker)
        ):
            raise ValueError(
                "Inconsistent worker variant or variant_source_sha256"
            )
        outputs = worker.get("output_sha256")
        if (
            not isinstance(outputs, dict)
            or set(outputs) != set(TABLES)
            or not all(_digest(value) for value in outputs.values())
        ):
            raise ValueError("Missing or malformed worker output_sha256")
    if pending:
        raise ValueError("Missing scenario receipts")
    return bundle
