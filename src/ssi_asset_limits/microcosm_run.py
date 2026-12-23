"""Run the certified US default in exact, isolated household batches.

SSI amounts defined for MONTH are calculated for each of the twelve months
of 2026 and summed; YEAR amounts are calculated for 2026. Monthly diagnostic
booleans are stored as the fraction of those months that are true (and
``*_january`` flags retain January's state for marital-unit checks). Resources
and age are January snapshots when their variables are monthly. Each engine
scenario runs in a fresh process admitted by ``heavy`` (see
``WORKER_MEM_GIB``); an interrupted run resumes from the workers that
finished. No engine calculation runs in the coordinator or unit tests.

Output weights use the model's 2026 weights, including its population
uprating; the separate input partition proof compares the unchanged 2024
frame weights (person weights inherited from households when not stored).
"""

from __future__ import annotations

import argparse
import importlib.metadata
import io
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib.resources import files
from itertools import batched
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from .microcosm_chunks import dataset_person_weights, person_entity_id_column
from .run_receipt import (
    METADATA_FILE,
    RECEIPT_FILE,
    code_digest,
    require_held_lock,
    run_lock,
    sha256_bytes,
    sha256_path,
    write_receipt,
)
from .strict_io import load_json, load_json_bytes, read_csv_bytes

SCENARIOS = ("baseline", "ten_twenty", "no_limit")
WORKER_TABLES = ("persons", "households", "persons_diagnostics")
YEAR = 2026
# Structural reforms that can be layered on the certified engine for a
# sensitivity run: name -> (module, class, what it changes). A run with a
# variant is never the published estimate; ``publish`` refuses it.
VARIANTS = {
    "resource_deeming": (
        "ssi_asset_limits.sensitivity.ssi_resource_deeming_reform",
        "SSIResourceDeemingReform",
        "SSI resource deeming from ineligible spouses and parents "
        "(20 CFR 416.1202) installed on the certified engine as a reform",
    ),
}
# Memory declared to the admission gate for each worker, and the ceiling a
# worker's measured peak may not pass.
WORKER_MEM_GIB = 18
ADMISSION_RETRIES = 5
PROVENANCE_FIELDS = {
    "analysis_year",
    "policyengine_version",
    "bundle_id",
    "model_package",
    "model_version",
    "dataset",
    "dataset_build_id",
    "dataset_sha256",
    "generated_at",
    "code_commit",
    "method_note",
}
DIAGNOSTIC_FLAGS = (
    "is_ssi_aged_blind_disabled",
    "meets_ssi_resource_test",
    "takes_up_ssi_if_eligible",
    "is_ssi_eligible",
    "is_disabled",
    "meets_ssi_disability_criteria",
)
MARITAL_FLAGS = (
    "ssi_claim_is_joint",
    "ssi_couple_computation_applies",
    "is_ssi_spousal_deeming_applies",
)
MARITAL_AMOUNTS = (
    "ssi_amount_if_eligible",
    "ssi_countable_income",
    "ssi_income_deemed_from_ineligible_spouse",
    "ssi_marital_earned_income",
    "ssi_marital_unearned_income",
)


def sha256_file(path: Path) -> str:
    return sha256_path(path)[0]


def write_marker(path: Path, data: dict) -> None:
    """Publish a complete JSON marker in one rename on the same filesystem."""
    stream = NamedTemporaryFile(mode="w", dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_bytes(path: Path, data: bytes) -> None:
    """Publish exactly these bytes in one rename on the same filesystem."""
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def csv_gz_bytes(frame: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    frame.to_csv(buffer, index=False, compression="gzip")
    return buffer.getvalue()


def _check_weights(
    chunk: Path, actual: pd.Series, expected: np.ndarray
) -> None:
    """The Census uprating factor is common within each population."""
    weights = actual.to_numpy(dtype=float)
    zero = expected == 0
    ratios = weights[~zero] / expected[~zero]
    if (
        (weights[zero] != 0).any()
        or not np.isfinite(ratios).all()
        or (ratios <= 0).any()
        or (ratios.size and ratios.max() > ratios.min() * (1 + 1e-6))
    ):
        raise ValueError(
            f"{chunk}: inconsistent engine {actual.name} uprating"
        )


def _check_engine_inputs(
    chunk: Path,
    persons: pd.DataFrame,
    households: pd.DataFrame,
    diagnostics: pd.DataFrame,
) -> None:
    """Match each engine row to the chunk by ID, regardless of row order."""
    with pd.HDFStore(chunk, "r") as store:
        people = store["person"]
        homes = store["household"]

    def aligned(frame: pd.DataFrame, ids: pd.Series) -> pd.DataFrame:
        indexed = frame.set_index(ids.name, drop=False)
        if (
            not ids.is_unique
            or not indexed.index.is_unique
            or set(ids) != set(indexed.index)
        ):
            raise ValueError(
                f"{chunk}: engine {ids.name} values differ from the chunk"
            )
        return indexed.loc[ids]

    people = aligned(people, persons["person_id"])
    homes = aligned(homes, households["household_id"])
    for actual, column in (
        (
            persons["household_id"],
            person_entity_id_column(people, "household"),
        ),
        (
            diagnostics["marital_unit_id"],
            person_entity_id_column(people, "marital_unit"),
        ),
        (persons["age"], "age"),
    ):
        if not np.array_equal(actual, people[column]):
            raise ValueError(
                f"{chunk}: engine {actual.name} values differ from the chunk"
            )
    _check_weights(
        chunk,
        households["household_weight"],
        homes["household_weight"].to_numpy(dtype=float),
    )
    _check_weights(
        chunk, persons["person_weight"], dataset_person_weights(people, homes)
    )


def _read_marker(path: Path) -> dict:
    """Treat an absent or truncated completion marker as unfinished."""
    try:
        marker = load_json(path)
    except (FileNotFoundError, ValueError):
        return {}
    return marker if isinstance(marker, dict) else {}


def verified_bundle(metadata: dict) -> tuple[str, str]:
    """Check a run's recorded bundle without requiring that engine locally."""
    provenance = metadata["provenance"]
    diagnostics = metadata["diagnostics"]
    bundle_id = provenance.get("bundle_id")
    version = provenance.get("policyengine_version")
    digest = diagnostics.get("bundle_manifest_sha256")
    workers = diagnostics.get("workers")
    if (
        not version
        or bundle_id != f"us-{version}"
        or not isinstance(digest, str)
        or not re.fullmatch(r"[0-9a-f]{64}", digest)
        or not isinstance(workers, list)
        or not workers
        or any(
            not isinstance(worker, dict)
            or worker.get("bundle_id") != bundle_id
            or worker.get("bundle_manifest_sha256") != digest
            for worker in workers
        )
    ):
        raise ValueError("Missing or inconsistent worker bundle provenance")
    return bundle_id, digest


def verify_candidate(path: Path, candidate: dict, certified: dict) -> str:
    """Bind the repaired population to the certified bundle and source."""
    if not path.is_file():
        raise ValueError(f"repaired chunk {path} is missing")
    digest = sha256_file(path)
    if (
        candidate.get("sha256") != digest
        or candidate.get("source_sha256")
        != certified["provenance"]["dataset_sha256"]
        or candidate.get("bundle_manifest_sha256")
        != certified["diagnostics"]["bundle_manifest_sha256"]
    ):
        raise ValueError("Candidate SHA-256, source or bundle mismatch")
    return digest


def peak_rss_gib() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (2**30 if sys.platform == "darwin" else 2**20)


POVERTY_FLAG_PREFIXES = ("in_poverty_", "in_deep_poverty_")


def is_flag(values: pd.Series) -> bool:
    """True for a boolean column or a numeric column of only 0 and 1."""
    if pd.api.types.is_bool_dtype(values):
        return True
    return bool(
        pd.api.types.is_numeric_dtype(values) and values.isin([0, 1]).all()
    )


def validate_run_frames(
    persons: pd.DataFrame,
    households: pd.DataFrame,
    diagnostics: pd.DataFrame,
) -> None:
    """Check the publisher's contract and IDs without importing the engine."""
    from .admin_checks import validate_engine_values

    person_columns = {
        "person_id",
        "household_id",
        "person_weight",
        "age",
        "ssi_countable_resources",
    } | {
        f"{name}_{scenario}"
        for scenario in SCENARIOS
        for name in ("ssi", "in_poverty", "in_deep_poverty")
    }
    household_columns = {"household_id", "household_weight"} | {
        f"{name}_{scenario}"
        for scenario in SCENARIOS
        for name in ("household_net_income", "snap", "income_tax")
    }
    diagnostic_columns = {"person_id"} | {
        f"{name}_{scenario}"
        for scenario in SCENARIOS
        for name in DIAGNOSTIC_FLAGS
    }
    for name, frame, columns, identifier in (
        ("persons", persons, person_columns, "person_id"),
        ("households", households, household_columns, "household_id"),
        ("diagnostics", diagnostics, diagnostic_columns, "person_id"),
    ):
        missing = columns - set(frame.columns)
        if missing:
            raise ValueError(f"{name}: missing columns {sorted(missing)}")
        if (
            frame[identifier].isna().any()
            or frame[identifier].duplicated().any()
        ):
            raise ValueError(f"{name}: missing or duplicate {identifier}")
        validate_engine_values(frame)
        numeric = frame.select_dtypes(include=["number", "bool"])
        if not np.isfinite(numeric.to_numpy(dtype=float)).all():
            raise ValueError(f"{name}: nonfinite values")
    if set(persons.household_id) != set(households.household_id):
        raise ValueError("persons/households: orphan household_id")
    if set(persons.person_id) != set(diagnostics.person_id):
        raise ValueError("diagnostics: person_id mismatch")


def write_run_metadata(
    out_dir: Path, provenance: dict, diagnostics: dict
) -> Path:
    if set(provenance) != PROVENANCE_FIELDS:
        missing = sorted(PROVENANCE_FIELDS - set(provenance))
        extra = sorted(set(provenance) - PROVENANCE_FIELDS)
        raise ValueError(
            f"provenance fields: missing={missing}, extra={extra}"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    destination = out_dir / "run_metadata.json"
    write_marker(
        destination, {"provenance": provenance, "diagnostics": diagnostics}
    )
    return destination


def _certified_runtime(release) -> str:
    """Check the carrier and every package selected by the US extra."""
    source = (
        files("policyengine")
        .joinpath("data", "bundle", "manifest.json")
        .read_bytes()
    )
    if release.source_sha256 != sha256_bytes(source):
        raise ValueError("US release and packaged bundle manifest disagree")
    bundle = load_json_bytes(source, "bundle manifest")
    us = bundle.get("extras", {}).get("us", [])
    required = {"policyengine-core", "policyengine-us", "spm-calculator"}
    if not required.issubset(us):
        raise ValueError("Incomplete US bundle runtime dependencies")

    versions = {}
    for name in ("policyengine", *us):
        pin = bundle.get("packages", {}).get(name, {}).get("version")
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as exc:
            raise ValueError(f"Missing US bundle package {name}") from exc
        if not pin or pin != installed:
            raise ValueError(
                f"Installed {name} {installed} does not match US bundle "
                f"version {pin}"
            )
        versions[name] = installed
    runtime = versions["policyengine"]
    if (
        bundle.get("bundle_version") != runtime
        or bundle.get("policyengine_version") != runtime
        or release.policyengine_version != runtime
        or release.bundle_id != f"us-{runtime}"
    ):
        raise ValueError(
            f"Installed policyengine {runtime} does not match US bundle "
            f"{release.bundle_id} for {release.policyengine_version}"
        )
    return versions["policyengine-us"]


def _certified_release():
    """Require the installed runtime and the bundled US default to agree."""
    from policyengine.provenance.manifest import get_release_manifest

    release = get_release_manifest("us")
    model = _certified_runtime(release)
    certification = release.certification
    if (
        release.model_package.name != "policyengine-us"
        or release.model_package.version != model
        or certification is None
        or certification.certified_for_model_version != model
    ):
        raise ValueError(
            f"Installed policyengine-us {model} does not match the "
            f"certified model for {release.bundle_id}"
        )
    artifact = release.certified_data_artifact
    dataset = release.datasets.get(release.default_dataset)
    if (
        artifact is None
        or artifact.dataset != release.default_dataset
        or not artifact.build_id
        or certification.data_build_id not in (None, artifact.build_id)
        or dataset is None
        or not re.fullmatch(r"[0-9a-f]{64}", dataset.sha256 or "")
        or artifact.sha256 not in (None, dataset.sha256)
    ):
        raise ValueError(
            f"{release.bundle_id} lacks a consistent certified default "
            "dataset, build ID and SHA-256"
        )
    return release


def certified_provenance() -> dict:
    return _provenance(_certified_release())


def _provenance(release) -> dict:
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()
    return {
        "analysis_year": YEAR,
        "policyengine_version": release.policyengine_version,
        "bundle_id": release.bundle_id,
        "model_package": release.model_package.name,
        "model_version": release.model_package.version,
        "dataset": release.default_dataset,
        "dataset_build_id": release.certified_data_artifact.build_id,
        "dataset_sha256": release.datasets[release.default_dataset].sha256,
        "generated_at": datetime.now(UTC).isoformat(),
        "code_commit": commit,
        "method_note": (
            "The population was run in household batches. Every marital, "
            "tax, SPM and family unit nests within one household, and no "
            "output published here depends on other households under this "
            "run's settings, which leave health benefits out of household "
            "income, so batching gives the same answer as one run."
        ),
    }


def prepare(
    out_dir: Path, chunk_size: int, cached_dataset: Path | None
) -> None:
    from policyengine.provenance.dataset_materialization import (
        materialize_dataset,
    )

    from .microcosm_chunks import split_household_dataset

    digest = code_digest()
    started = time.monotonic()
    release = _certified_release()
    dataset = release.datasets[release.default_dataset]
    data_dir = out_dir / "chunks" / "source"
    data_dir.mkdir(parents=True, exist_ok=True)
    # Preseeding a verified local copy only avoids a redundant download;
    # the exact bundled materializer still selects and verifies the default.
    if cached_dataset is not None:
        if sha256_file(cached_dataset) != dataset.sha256:
            raise ValueError(
                "cached dataset sha256 does not match certification"
            )
        destination = data_dir / Path(dataset.path).name
        if not destination.exists():
            shutil.copyfile(cached_dataset, destination)
    source = materialize_dataset("us", data_dir=data_dir)
    if sha256_file(Path(source.path)) != dataset.sha256:
        raise ValueError("materialized dataset sha256 mismatch")
    manifest_path = out_dir / "chunk_manifest.json"
    manifest_path.unlink(missing_ok=True)
    manifest = split_household_dataset(
        Path(source.path), out_dir / "chunks" / "population", chunk_size
    )
    for chunk in manifest["chunks"]:
        chunk["sha256"] = sha256_file(Path(chunk["path"]))
    manifest.update(
        {
            "code_digest": digest,
            "source_uri": source.source_uri,
            "source_sha256": dataset.sha256,
            "preparation_peak_rss_gib": peak_rss_gib(),
            "preparation_wall_seconds": time.monotonic() - started,
        }
    )
    write_marker(manifest_path, manifest)


def _periods(simulation, name: str) -> list[str | int]:
    variable = simulation.tax_benefit_system.variables[name]
    if str(variable.definition_period).lower() == "month":
        return [f"{YEAR}-{month:02d}" for month in range(1, 13)]
    return [YEAR]


def _calculate(simulation, name: str, entity: str, kind="amount"):
    periods = _periods(simulation, name)
    if kind == "snapshot":
        periods = periods[:1]
    arrays = [
        np.asarray(simulation.calculate(name, period, map_to=entity))
        for period in periods
    ]
    if kind in ("snapshot", "flag"):
        return np.mean(arrays, axis=0) if len(arrays) > 1 else arrays[0]
    return np.sum(arrays, axis=0) if len(arrays) > 1 else arrays[0]


def _check_variant(variant: str | None) -> None:
    if variant is not None and variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    if variant == "resource_deeming":
        from policyengine_us.system import system

        if "ssi_resources_deemed_from_ineligible_parent" in system.variables:
            raise ValueError(
                "SSI resource deeming is native in this policyengine-us. "
                "Run without --variant resource_deeming."
            )


def _variant_reform(variant: str):
    import importlib

    _check_variant(variant)
    module, name, _ = VARIANTS[variant]
    return getattr(importlib.import_module(module), name)


# Paths whose contents decide what a run computes; result files are not code.
CODE_PATHS = ("src", "scripts", "pyproject.toml", "uv.lock")


def code_state() -> dict:
    """The analysis code's commit and whether the code differs from it."""
    root = Path(__file__).resolve().parents[2]
    commit = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = subprocess.check_output(
        [
            "git",
            "-C",
            str(root),
            "status",
            "--porcelain",
            "--untracked-files=normal",
            "--",
            *CODE_PATHS,
        ],
        text=True,
    ).strip()
    return {"code_commit": commit, "code_dirty": bool(dirty)}


def variant_source_sha256(variant: str | None) -> str | None:
    """SHA-256 of the module that defines a variant's reform, as installed."""
    if variant is None:
        return None
    import importlib.util

    spec = importlib.util.find_spec(VARIANTS[variant][0])
    return sha256_file(Path(spec.origin))


def run_worker(
    chunk: Path, scenario: str, destination: Path, variant: str | None = None
) -> None:
    from policyengine import us

    from .reform import create_asset_limit_reform

    started = time.monotonic()
    digest = code_digest()
    release = _certified_release()
    chunk_sha256 = sha256_file(chunk)
    reforms = []
    if variant is not None:
        # The structural change goes first so the limit reform's parameters
        # are the ones its formulas read.
        reforms.append(_variant_reform(variant))
    if scenario != "baseline":
        individual, couple = (
            (10_000, 20_000) if scenario == "ten_twenty" else (1e12, 1e12)
        )
        reforms.append(
            create_asset_limit_reform(individual, couple, start_year=YEAR)
        )
    kwargs = {}
    if reforms:
        kwargs["reform"] = reforms[0] if len(reforms) == 1 else tuple(reforms)
    simulation = us.managed_microsimulation(
        dataset=str(chunk), allow_unmanaged=True, **kwargs
    )
    persons = pd.DataFrame(
        {
            "person_id": simulation.populations["person"].ids,
            "household_id": _calculate(
                simulation, "household_id", "person", "snapshot"
            ),
            "person_weight": _calculate(
                simulation, "person_weight", "person", "snapshot"
            ),
            "age": _calculate(simulation, "age", "person", "snapshot"),
            "ssi_countable_resources": _calculate(
                simulation, "ssi_countable_resources", "person", "snapshot"
            ),
            f"ssi_{scenario}": _calculate(simulation, "ssi", "person"),
            f"in_poverty_{scenario}": _calculate(
                simulation, "spm_unit_is_in_spm_poverty", "person", "flag"
            ),
            f"in_deep_poverty_{scenario}": _calculate(
                simulation, "spm_unit_is_in_deep_spm_poverty", "person", "flag"
            ),
        }
    )
    households = pd.DataFrame(
        {
            "household_id": simulation.populations["household"].ids,
            "household_weight": _calculate(
                simulation, "household_weight", "household", "snapshot"
            ),
            **{
                f"{name}_{scenario}": _calculate(simulation, name, "household")
                for name in ("household_net_income", "snap", "income_tax")
            },
        }
    )
    diagnostics = persons[["person_id", "household_id"]].copy()
    diagnostics["marital_unit_id"] = _calculate(
        simulation, "marital_unit_id", "person", "snapshot"
    )
    for name in DIAGNOSTIC_FLAGS + MARITAL_FLAGS:
        diagnostics[f"{name}_{scenario}"] = _calculate(
            simulation, name, "person", "flag"
        )
        diagnostics[f"{name}_{scenario}_january"] = _calculate(
            simulation, name, "person", "snapshot"
        )
    for name in MARITAL_AMOUNTS:
        diagnostics[f"{name}_{scenario}"] = _calculate(
            simulation, name, "person"
        )
    _check_engine_inputs(chunk, persons, households, diagnostics)
    destination.mkdir(parents=True, exist_ok=True)
    receipt_path = destination / "receipt.json"
    receipt_path.unlink(missing_ok=True)
    output_sha256 = {}
    for name, frame in zip(
        WORKER_TABLES, (persons, households, diagnostics), strict=True
    ):
        # Hash the bytes this worker made, not the file afterwards: a worker
        # left running by a killed coordinator may still write here.
        path = destination / f"{name}.csv.gz"
        data = csv_gz_bytes(frame)
        write_bytes(path, data)
        output_sha256[path.name] = sha256_bytes(data)
    receipt = {
        "bundle_id": release.bundle_id,
        "bundle_manifest_sha256": release.source_sha256,
        "chunk": str(chunk),
        "chunk_sha256": chunk_sha256,
        "output_sha256": output_sha256,
        "scenario": scenario,
        "variant": variant,
        "variant_source_sha256": variant_source_sha256(variant),
        "code_digest": digest,
        **code_state(),
        "peak_rss_gib": peak_rss_gib(),
        "wall_seconds": time.monotonic() - started,
        "legacy_input_renames": simulation.policyengine_bundle.get(
            "legacy_input_renames", {}
        ),
        "spm": simulation.policyengine_bundle["spm"],
    }
    write_marker(receipt_path, receipt)
    print(json.dumps(receipt), flush=True)


def require_current_code(receipts: Iterable[dict]) -> None:
    """An earlier worker can become stale while later workers are running."""
    current = code_digest()
    if any(receipt.get("code_digest") != current for receipt in receipts):
        raise ValueError("Run inputs were computed with different code")


def _merge_scenarios(
    workers: Path, filename: str, identifier: str, receipts: Iterable[dict]
) -> pd.DataFrame:
    """Parse exactly the bytes covered by the already accepted receipts."""
    merged = None
    for scenario, receipt in zip(SCENARIOS, receipts, strict=True):
        path = workers / scenario / f"{filename}.csv.gz"
        data = path.read_bytes()
        if (
            receipt["scenario"] != scenario
            or sha256_bytes(data) != receipt["output_sha256"][path.name]
        ):
            raise ValueError(f"{path} differs from the worker receipt")
        frame = read_csv_bytes(data, str(path))
        if frame[identifier].duplicated().any():
            raise ValueError(f"duplicate {identifier} in {workers}/{scenario}")
        frame = frame.set_index(identifier)
        if merged is None:
            merged = frame
            continue
        if set(merged.index) != set(frame.index):
            raise ValueError(f"scenario ID mismatch in {workers}")
        frame = frame.loc[merged.index]
        shared = set(merged.columns) & set(frame.columns)
        for column in shared:
            if not np.array_equal(merged[column], frame[column]):
                raise ValueError(f"scenario changed fixed column {column}")
        merged = merged.join(frame.drop(columns=sorted(shared)))
    return merged.reset_index()


def assemble_run(
    workers_dir: Path, receipts: list[dict], out_dir: Path
) -> dict[str, float]:
    """Assemble workers in the manifest's chunk and scenario order."""
    require_current_code(receipts)
    tables = {}
    for filename, identifier in (
        ("persons", "person_id"),
        ("households", "household_id"),
        ("persons_diagnostics", "person_id"),
    ):
        tables[filename] = pd.concat(
            [
                _merge_scenarios(
                    workers_dir / f"chunk_{i:04d}", filename, identifier, batch
                )
                for i, batch in enumerate(
                    batched(receipts, len(SCENARIOS), strict=True)
                )
            ],
            ignore_index=True,
        )
    return write_tables(out_dir, tables)


def write_tables(
    out_dir: Path, tables: dict[str, pd.DataFrame]
) -> dict[str, float]:
    validate_run_frames(
        tables["persons"], tables["households"], tables["persons_diagnostics"]
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    for filename, frame in tables.items():
        frame.to_csv(out_dir / f"{filename}.csv.gz", index=False)
    return {
        entity: float(tables[f"{entity}s"][f"{entity}_weight"].sum())
        for entity in ("person", "household")
    }


def _admitted(arguments: list[str], lock_fd: int) -> None:
    command = [
        "heavy",
        "--mem",
        str(WORKER_MEM_GIB),
        "--",
        sys.executable,
        "-m",
        "ssi_asset_limits.microcosm_run",
        *arguments,
        "--lock-fd",
        str(lock_fd),
    ]
    # heavy exits 71 when its queue could not be joined and 75 when it gave
    # up waiting; neither means the worker ran, so those are retried.
    for attempt in range(ADMISSION_RETRIES):
        returncode = _run_in_group(command, lock_fd)
        if returncode == 0:
            return
        if returncode not in (71, 75) or attempt == ADMISSION_RETRIES - 1:
            raise subprocess.CalledProcessError(returncode, command)
        time.sleep(60 * (attempt + 1))


def _run_in_group(command: list[str], lock_fd: int) -> int:
    # Kill the group on a catchable interruption. On SIGKILL, heavy keeps
    # the writer lock while it waits for (or execs) the child.
    # The child checks the descriptor. If a launcher closes inherited
    # descriptors, the child refuses to write.
    process = subprocess.Popen(
        command, start_new_session=True, pass_fds=(lock_fd,)
    )
    try:
        return process.wait()
    except BaseException:
        if process.poll() is None:
            import signal

            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        raise


def chunks_match(manifest: dict) -> bool:
    """Verify the ordered partition that the coordinator will actually use."""
    paths = manifest.get("chunk_paths")
    chunks = manifest.get("chunks")
    if (
        not isinstance(paths, list)
        or not paths
        or not all(isinstance(path, str) for path in paths)
        or len(set(paths)) != len(paths)
        or not isinstance(chunks, list)
        or len(chunks) != len(paths)
        or manifest.get("chunk_count") != len(paths)
    ):
        return False
    return all(
        isinstance(chunk, dict)
        and chunk.get("path") == path
        and Path(path).is_file()
        and chunk.get("sha256") == sha256_file(Path(path))
        for path, chunk in zip(paths, chunks, strict=True)
    )


def _prepared(
    manifest_path: Path, chunk_size: int, dataset_sha256: str
) -> dict | None:
    """Only reuse chunks prepared by this code from this source."""
    manifest = _read_marker(manifest_path)
    if (
        manifest.get("code_digest") != code_digest()
        or manifest.get("source_sha256") != dataset_sha256
        or manifest.get("chunk_size") != chunk_size
        or not chunks_match(manifest)
    ):
        return None
    return manifest


def worker_matches_code_and_path(receipt: dict, chunk: Path) -> bool:
    return (
        receipt.get("chunk") == str(chunk)
        and receipt.get("code_digest") == code_digest()
    )


def _finished(
    destination: Path,
    chunk: Path,
    scenario: str,
    bundle_id: str,
    variant: str | None = None,
    *,
    bundle_manifest_sha256: str | None = None,
) -> dict | None:
    """Return the receipt only if it still describes this worker's files."""
    receipt = _read_marker(destination / "receipt.json")
    outputs = receipt.get("output_sha256")
    if (
        receipt.get("bundle_id") != bundle_id
        or receipt.get("scenario") != scenario
        or not worker_matches_code_and_path(receipt, chunk)
        or receipt.get("variant") != variant
        or receipt.get("variant_source_sha256")
        != variant_source_sha256(variant)
        or not isinstance(outputs, dict)
        or not receipt.get("bundle_manifest_sha256")
    ):
        return None
    if bundle_manifest_sha256 is None:
        release = _certified_release()
        if release.bundle_id != bundle_id:
            return None
        bundle_manifest_sha256 = release.source_sha256
    if (
        receipt["bundle_manifest_sha256"] != bundle_manifest_sha256
        or not chunk.is_file()
        or receipt.get("chunk_sha256") != sha256_file(chunk)
    ):
        return None
    for name in WORKER_TABLES:
        path = destination / f"{name}.csv.gz"
        if not path.is_file() or outputs.get(path.name) != sha256_file(path):
            return None
    return receipt


@contextmanager
def run_writer(out_dir: Path) -> Iterator[int]:
    """Exclude other writers from the completion check through the receipt."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with run_lock(out_dir, exclusive=True) as lock_fd:
        assert lock_fd is not None  # Writers always lock the file.
        if (out_dir / METADATA_FILE).exists():
            raise ValueError("out-dir already contains a completed run")
        # A leftover receipt without metadata cannot describe the new run.
        (out_dir / RECEIPT_FILE).unlink(missing_ok=True)
        yield lock_fd


def run(
    out_dir: Path,
    chunk_size: int,
    cached_dataset: Path | None,
    variant: str | None = None,
) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    _check_variant(variant)
    with run_writer(out_dir) as lock_fd:
        _run_locked(out_dir, chunk_size, cached_dataset, variant, lock_fd)
        write_receipt(out_dir)


def _run_locked(
    out_dir: Path,
    chunk_size: int,
    cached_dataset: Path | None,
    variant: str | None,
    lock_fd: int,
) -> None:
    started = time.monotonic()
    release = _certified_release()
    provenance = _provenance(release)
    if variant is not None:
        provenance["method_note"] += (
            f" Sensitivity variant, not the certified engine: "
            f"{VARIANTS[variant][2]}."
        )
    freeze_path = out_dir / "uv-pip-freeze.txt"
    freeze_path.write_text(
        subprocess.check_output(
            ["uv", "pip", "freeze", "--python", sys.executable], text=True
        )
    )
    manifest_path = out_dir / "chunk_manifest.json"
    dataset_sha256 = provenance["dataset_sha256"]
    manifest = _prepared(manifest_path, chunk_size, dataset_sha256)
    if manifest is None:
        prep_args = ["_prepare", "--out-dir", str(out_dir)]
        if cached_dataset:
            prep_args += ["--cached-dataset", str(cached_dataset)]
        _admitted([*prep_args, "--chunk-size", str(chunk_size)], lock_fd)
        manifest = _prepared(manifest_path, chunk_size, dataset_sha256)
        if manifest is None:
            raise ValueError(
                "Prepared chunks differ from the certified dataset"
            )
    receipts = []
    for index, chunk in enumerate(manifest["chunk_paths"]):
        for scenario in SCENARIOS:
            destination = out_dir / "workers" / f"chunk_{index:04d}" / scenario
            print(
                f"chunk {index + 1}/{manifest['chunk_count']} {scenario}",
                flush=True,
            )
            worker = (
                destination,
                Path(chunk),
                scenario,
                release.bundle_id,
                variant,
            )
            receipt = _finished(
                *worker, bundle_manifest_sha256=release.source_sha256
            )
            if receipt is None:
                worker_args = [
                    "_worker",
                    "--chunk",
                    chunk,
                    "--scenario",
                    scenario,
                    "--out-dir",
                    str(destination),
                ]
                if variant is not None:
                    worker_args += ["--variant", variant]
                _admitted(worker_args, lock_fd)
                receipt = _finished(
                    *worker, bundle_manifest_sha256=release.source_sha256
                )
            if (
                receipt is None
                or receipt["chunk_sha256"]
                != manifest["chunks"][index]["sha256"]
            ):
                raise ValueError(f"Worker failed verification: {destination}")
            receipts.append(receipt)
            if receipt["peak_rss_gib"] > WORKER_MEM_GIB:
                raise RuntimeError(
                    f"Worker peak exceeds {WORKER_MEM_GIB} GiB; rerun in "
                    "a new directory with --chunk-size "
                    f"{max(1, chunk_size // 2)}"
                )
    output_weight_totals = assemble_run(out_dir / "workers", receipts, out_dir)
    diagnostics = {
        **manifest,
        "bundle_manifest_sha256": release.source_sha256,
        "variant": variant,
        "variant_source_sha256": variant_source_sha256(variant),
        "output_weight_totals": output_weight_totals,
        "output_weight_year": YEAR,
        "input_weight_year": 2024,
        "per_chunk_peak_rss_gib": [
            {
                "chunk_index": i,
                **{
                    s: receipts[i * len(SCENARIOS) + j]["peak_rss_gib"]
                    for j, s in enumerate(SCENARIOS)
                },
            }
            for i in range(manifest["chunk_count"])
        ],
        "workers": receipts,
        "wall_seconds": time.monotonic() - started,
        "uv_pip_freeze_path": str(freeze_path),
        "annualization": (
            "MONTH amounts sum all twelve months; MONTH flags are fractions "
            "of true months; age and resources use January; YEAR variables "
            "are calculated for 2026."
        ),
    }
    write_run_metadata(out_dir, provenance, diagnostics)
    from .microcosm_checks import write_checks

    write_checks(out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=("_prepare", "_worker"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--lock-fd", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--chunk-size", type=int, default=8_000)
    parser.add_argument("--cached-dataset", type=Path)
    parser.add_argument("--chunk", type=Path)
    parser.add_argument("--scenario", choices=SCENARIOS)
    parser.add_argument(
        "--variant",
        choices=sorted(VARIANTS),
        help="Layer a structural reform on the engine (sensitivity run).",
    )
    args = parser.parse_args()
    args.out_dir = args.out_dir.resolve()
    if args.mode is not None:
        if args.lock_fd is None:
            parser.error(
                "_prepare and _worker require --lock-fd and are started "
                "by the runner, which holds the run's lock"
            )
        try:
            require_held_lock(args.out_dir, args.lock_fd)
        except (OSError, ValueError, OverflowError) as error:
            parser.error(str(error))
    if args.mode == "_prepare":
        prepare(args.out_dir, args.chunk_size, args.cached_dataset)
    elif args.mode == "_worker":
        if args.chunk is None or args.scenario is None:
            parser.error("_worker requires --chunk and --scenario")
        run_worker(args.chunk, args.scenario, args.out_dir, args.variant)
    else:
        run(args.out_dir, args.chunk_size, args.cached_dataset, args.variant)


if __name__ == "__main__":
    main()
