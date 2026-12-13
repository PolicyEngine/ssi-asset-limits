"""Check whether the 2026 SSI estimate is ready for an independent follow-up.

The gate passes iff all six items pass. A missing measurement is unknown
and any unknown closes the gate. Moving a measurement toward its benchmark
can never change a pass to a failure. G1, G3 and G4 ask for a measure
within a distance of its benchmark, and both ends are inclusive. G2 and G5
ask for fewer than 2% and 5%, so exactly 2% and 5% fail.

Release diagnostics are a preview only. Archived checks without the original
run can be inspected separately, but cannot establish a passing gate.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

from .admin_checks import (
    SSA_WITH_SOCIAL_SECURITY,
    LegacyFingerprint,
    verify_run_fingerprint,
    weight_sum,
)
from .comparators import (
    SSA_FEDERAL_PAYMENT_RECIPIENTS_DEC_2024,
    SSA_SSI_MONTHLY_DEC_2024_LABEL,
)
from .microcosm_chunks import dataset_person_weights
from .microcosm_run import SCENARIOS, _certified_release, sha256_file

# The six agreed limits. Sources supply the reference values, not the limits.
# G1: 2026 people with positive annual SSI vs December 2024 federal payments.
# Apply the relative percent tolerance to each age band separately.
COUNT_TOLERANCE_PCT = 5
COUNT_SOURCE = f"SSA {SSA_SSI_MONTHLY_DEC_2024_LABEL}"
COUNTS = {
    "18-64": SSA_FEDERAL_PAYMENT_RECIPIENTS_DEC_2024["adults_18_64"],
    "65+": SSA_FEDERAL_PAYMENT_RECIPIENTS_DEC_2024["elderly_65_plus"],
}
SOCIAL_SECURITY_TABLE = "recipients_with_social_security.csv"
# G2: percent of new 65+ recipients in 2026, CPS SS_VAL erased in the frame.
ERASED_LIMIT_PCT = 2
ERASED_TABLE = "new_recipients_with_erased_social_security.csv"
# G3: percentage points around the December 2024 SSA share, to two decimals.
OVERLAP_TOLERANCE_PP = 10
OVERLAP_SOURCE = "SSA SSI Annual Statistical Report 2024, Table 9"
_both, _all = SSA_WITH_SOCIAL_SECURITY["65 or older"]
OVERLAP_PCT = round(100 * _both / _all, 2)
# G4: percentage points around the 2024 married share among all people 65+.
MARRIED_TOLERANCE_PP = 5
MARRIED_SOURCE = "ACS 2024 S1201"
MARRIED_PCT = 56.1
# G5: percent of new 18-64 recipients in 2026 who reported SSI in the CPS.
REPORTING_LIMIT_PCT = 5
REPORTING_TABLE = "new_recipients_by_reporting.csv"
# G6: first line of the independent review for this rerun.
VERDICTS = ("VERDICT: APPROVE", "VERDICT: SHIP")

ITEMS = {
    "G1": "Current-law SSI recipients",
    "G2": "Erased Social Security, new recipients 65+",
    "G3": "Social Security among SSI recipients 65+",
    "G4": "Married among all people 65+",
    "G5": "CPS SSI reports, new recipients 18-64",
    "G6": "Independent review",
}


def gate_passes(items: dict) -> bool:
    return items.keys() == ITEMS.keys() and all(
        item["status"] == "pass" for item in items.values()
    )


def _number(value, maximum=math.inf) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if math.isfinite(number) and 0 <= number <= maximum:
        return number
    return None


def _quantity(value) -> Fraction | None:
    """Use the decimal digits the writer supplied, before float conversion."""
    if isinstance(value, Fraction):
        return value
    if _number(value) is None:
        return None
    try:
        decimal = Decimal(str(value))
    except InvalidOperation:
        return None
    if not decimal:
        return Fraction(0)
    if not float(decimal):  # underflow is not a measured zero
        return None
    return Fraction(decimal)


def _ratio(numerator, denominator) -> Fraction | None:
    part, total = _quantity(numerator), _quantity(denominator)
    if part is None or not total or part > total:
        return None
    return part * 100 / total


def _status(
    measured, benchmark, tolerance, *, relative=False, inclusive=True
) -> str:
    if measured is None or benchmark is None:
        return "unknown"
    # Compare decimal inputs at the stated bounds without rounding the data.
    target = Fraction(str(benchmark))
    limit = Fraction(str(tolerance))
    if relative:
        if target <= 0:
            return "unknown"
        limit *= target / 100
    distance = abs(Fraction(str(measured)) - target)
    inside = distance <= limit if inclusive else distance < limit
    return "pass" if inside else "fail"


def _counts(measured: dict, benchmark: dict, source: str) -> dict:
    statuses = {
        age: _status(
            measured[age], benchmark[age], COUNT_TOLERANCE_PCT, relative=True
        )
        for age in COUNTS
    }
    status = "pass"
    if "unknown" in statuses.values():
        status = "unknown"
    elif "fail" in statuses.values():
        status = "fail"
    return {
        "status": status,
        "by_age": statuses,
        "unit": "people",
        "measured": {age: _number(value) for age, value in measured.items()},
        "benchmark": benchmark,
        "threshold": COUNT_TOLERANCE_PCT,
        "threshold_unit": "relative %",
        "source": source,
    }


def _share(measured, benchmark, tolerance, source, inclusive=True) -> dict:
    return {
        "status": _status(measured, benchmark, tolerance, inclusive=inclusive),
        "unit": "percent",
        "measured": _number(measured),
        "benchmark": benchmark,
        "threshold": tolerance,
        "threshold_unit": "percentage points",
        "source": source,
    }


def _review(path: Path | None) -> dict:
    first = None
    if path and path.is_file():
        with path.open() as file:
            first = file.readline().rstrip("\r\n")
    status = "unknown"
    if first is not None:
        status = "pass" if first.startswith(VERDICTS) else "fail"
    return {
        "status": status,
        "measured": first,
        "benchmark": list(VERDICTS),
        "threshold": "First line starts with either verdict",
        "source": path.name if path else "Independent review file",
    }


def _columns(store: pd.HDFStore, key: str, names: list[str]) -> pd.DataFrame:
    storer = store.get_storer(key)
    if storer.is_table:
        return store.select(key, columns=names)
    # A fixed-format pandas frame cannot use select(columns=...). Slice
    # just the requested numeric columns in each dtype block instead.
    columns = {}
    for i in range(storer.nblocks):
        labels = storer.read_index(f"block{i}_items")
        for j, name in enumerate(labels):
            if name in names:
                columns[name] = getattr(storer.group, f"block{i}_values")[:, j]
    return pd.DataFrame(columns)


def married_share_pct(frame: Path | None) -> Fraction | None:
    if frame is None or not frame.is_file():
        return None
    try:
        with pd.HDFStore(frame, "r") as store:
            people = _columns(
                store,
                "person",
                ["age", "A_MARITL", "person_household_id", "household_id"],
            )
            households = _columns(
                store, "household", ["household_id", "household_weight"]
            )
        if (
            not np.isfinite(people["age"]).all()
            or households["household_id"].isna().any()
            or households["household_id"].duplicated().any()
        ):
            return None
        older = people.loc[people["age"] >= 65]
        # No person_weight is selected, so each person gets their household's
        # weight even when the frame also supplies explicit person weights.
        weights = dataset_person_weights(older, households)
        codes = older["A_MARITL"]
    except (KeyError, ValueError, TypeError, OSError, RuntimeError):
        return None
    if (
        not np.isfinite(weights).all()
        or (weights < 0).any()
        or not codes.isin(range(1, 8)).all()
    ):
        return None
    married = codes.isin([1, 2, 3]).to_numpy()
    return _ratio(weight_sum(weights[married]), weight_sum(weights))


def _one(rows, **filters) -> dict:
    """Missing or ambiguous rows cannot establish a measurement."""
    if not isinstance(rows, list):
        return {}
    matches = [
        row
        for row in rows
        if isinstance(row, dict)
        and all(row.get(key) == value for key, value in filters.items())
    ]
    return matches[0] if len(matches) == 1 else {}


# Weighted numerator, denominator and display percentage in each writer.
MEASURES = {
    SOCIAL_SECURITY_TABLE: (
        "policyengine_with_social_security",
        "policyengine_recipients",
        "policyengine_share_pct",
    ),
    ERASED_TABLE: (
        "with_erased_social_security",
        "new_recipients",
        "share_pct",
    ),
    REPORTING_TABLE: ("reporting_ssi_in_cps", "recipients", "share_pct"),
}
OPTIONAL_COLUMNS = {
    SOCIAL_SECURITY_TABLE: {
        "scenario",
        "ssa_with_social_security",
        "ssa_share_pct",
    },
    ERASED_TABLE: {"records", "median_reported_social_security"},
    REPORTING_TABLE: set(),
}


def _table(checks: Path | dict | None, name: str) -> dict:
    """Read a complete, unambiguous table or establish no measurements."""
    if checks is None:
        return {}
    numerator, denominator, display = MEASURES[name]
    required = {"age_band", numerator, denominator, display}
    if name == SOCIAL_SECURITY_TABLE:
        scenarios = {"current_law", "baseline"}
    else:
        required.add("scenario")
        scenarios = {"ten_twenty", "no_limit"}
        if name == REPORTING_TABLE:
            scenarios.add("current_law")
    result = {}
    try:
        data = (
            checks[name]
            if isinstance(checks, dict)
            else (checks / name).read_bytes()
        )
        reader = csv.reader(StringIO(data.decode(), newline=""), strict=True)
        header = next(reader, [])
        columns = set(header)
        if (
            len(columns) != len(header)
            or not required <= columns <= required | OPTIONAL_COLUMNS[name]
        ):
            return {}
        for fields in reader:
            row = dict(zip(header, fields, strict=True))
            scenario = row.get("scenario", "current_law")
            band = row["age_band"]
            if (
                scenario not in scenarios
                or band not in SSA_WITH_SOCIAL_SECURITY
            ):
                return {}
            key = ("current_law" if scenario == "baseline" else scenario, band)
            if key in result:
                return {}
            total = _quantity(row[denominator])
            part = _quantity(row[numerator])
            pct = _quantity(row[display])
            if (
                total is None
                or part is None
                or pct is None
                or part > total
                or pct > 100
            ):
                return {}
            # For empty bands the writers emit zero. Such a share is unknown.
            ratio = _ratio(part, total)
            # Accept the writer's float display and the correctly rounded
            # ratio. Only the exact counts determine the gate decision.
            published = 100 * float(part) / float(total) if total else 0
            if pct not in (_quantity(published), _quantity(float(ratio or 0))):
                return {}
            result[key] = total, ratio
    except (OSError, ValueError, csv.Error):
        return {}
    return result


def _items(
    checks: Path | dict | None, frame: Path | None, review: Path | None
):
    current = _table(checks, SOCIAL_SECURITY_TABLE)
    adult, _ = current.get(("current_law", "18-64"), (None, None))
    older, overlap = current.get(("current_law", "65 or older"), (None, None))
    counts = {"18-64": adult, "65+": older}
    _, erased = _table(checks, ERASED_TABLE).get(
        ("ten_twenty", "65 or older"), (None, None)
    )
    _, reporting = _table(checks, REPORTING_TABLE).get(
        ("ten_twenty", "18-64"), (None, None)
    )
    return {
        "G1": _counts(
            counts, COUNTS, f"{SOCIAL_SECURITY_TABLE} / {COUNT_SOURCE}"
        ),
        "G2": _share(
            erased,
            0,
            ERASED_LIMIT_PCT,
            ERASED_TABLE,
            inclusive=False,
        ),
        "G3": _share(
            overlap,
            OVERLAP_PCT,
            OVERLAP_TOLERANCE_PP,
            f"{SOCIAL_SECURITY_TABLE} / {OVERLAP_SOURCE}",
        ),
        "G4": _share(
            married_share_pct(frame),
            MARRIED_PCT,
            MARRIED_TOLERANCE_PP,
            f"Frame A_MARITL / {MARRIED_SOURCE}",
        ),
        "G5": _share(
            reporting,
            0,
            REPORTING_LIMIT_PCT,
            REPORTING_TABLE,
            inclusive=False,
        ),
        "G6": _review(review),
    }


def _baseline_problem(
    provenance: dict, diagnostics: dict, inputs: dict
) -> str:
    """Require the certified US default and one worker per scenario."""
    if not provenance.get("dataset_sha256"):
        return "The run records no dataset SHA-256."
    if (
        provenance.get("analysis_year") != 2026
        or diagnostics.get("output_weight_year", 2026) != 2026
    ):
        return "The gate requires analysis year 2026."
    for record in (provenance, diagnostics):
        if (
            record.get("variant") is not None
            or record.get("variant_source_sha256") is not None
        ):
            return "A sensitivity run cannot pass the gate."
    if provenance["dataset_sha256"] != diagnostics.get("source_sha256"):
        return "The dataset and source SHA-256 must agree."
    release = _certified_release()
    expected = {
        "policyengine_version": release.policyengine_version,
        "bundle_id": release.bundle_id,
        "model_package": release.model_package.name,
        "model_version": release.model_package.version,
        "dataset": release.default_dataset,
        "dataset_build_id": release.certified_data_artifact.build_id,
        "dataset_sha256": release.datasets[release.default_dataset].sha256,
    }
    for key, value in expected.items():
        if provenance.get(key) != value:
            return f"Run {key} disagrees with the certified US bundle."
    pending = {
        (path, scenario)
        for path in diagnostics["chunk_paths"]
        for scenario in SCENARIOS
    }
    workers = diagnostics.get("workers")
    if not isinstance(workers, list):
        return "Missing scenario receipts."
    # The published 6.2.5 run predates worker bundle and variant fields.
    # Never fill in a missing field on an otherwise modern set of receipts.
    legacy = (
        release.bundle_id == "us-6.2.5"
        and "variant" not in diagnostics
        and all(
            isinstance(worker, dict)
            and "bundle_id" not in worker
            and "variant" not in worker
            for worker in workers
        )
    )
    for worker in workers:
        if not isinstance(worker, dict):
            return "Invalid scenario receipt."
        chunk, scenario = worker.get("chunk"), worker.get("scenario")
        if (
            not isinstance(chunk, str)
            or scenario not in SCENARIOS
            or (chunk, scenario) not in pending
            or worker.get("chunk_sha256")
            != inputs[f"chunk:{Path(chunk).name}"]
            or worker.get("variant") is not None
            or worker.get("variant_source_sha256") is not None
            or (not legacy and worker.get("bundle_id") != release.bundle_id)
        ):
            return "Inconsistent chunk or scenario receipt."
        pending.remove((chunk, scenario))
    return "Missing scenario receipts." if pending else ""


def _run_frame(
    digest: str | None, frame: Path | None
) -> tuple[Path | None, str]:
    """Only project G4 columns once we know this is the run's frame."""
    if frame is None or not frame.is_file():
        return None, ""
    if not digest:
        return None, " G4 is unknown. The run records no dataset SHA-256."
    if sha256_file(frame) != digest:
        return None, " G4 is unknown. The frame SHA-256 differs from the run."
    return frame, ""


def evaluate_gate(
    run_dir: Path,
    checks_dir: Path,
    frame: Path | None = None,
    review: Path | None = None,
) -> dict:
    path = run_dir / "run_metadata.json"
    raw = path.read_bytes() if path.is_file() else b"{}"
    metadata = json.loads(raw)
    if not isinstance(metadata, dict):
        raise ValueError("Invalid run metadata")
    provenance = metadata.get("provenance")
    if not isinstance(provenance, dict):
        provenance = {}
    digest = provenance.get("dataset_sha256")
    identity = {
        "directory": str(run_dir),
        "metadata_sha256": hashlib.sha256(raw).hexdigest()
        if path.is_file()
        else None,
        **{
            key: provenance.get(key)
            for key in (
                "analysis_year",
                "bundle_id",
                "dataset_build_id",
                "dataset_sha256",
                "code_commit",
            )
        },
    }
    legacy = False
    try:
        checks, inputs = verify_run_fingerprint(checks_dir, run_dir)
    except LegacyFingerprint:
        note = "Unverified archive. Regenerate checks to verify the tables."
        checks = checks_dir
        legacy = True
    except FileNotFoundError as error:
        note = f"Cannot verify checks. Missing {error.filename}."
        checks = None
    else:
        if identity["metadata_sha256"] != inputs["run_metadata.json"]:
            raise ValueError("Run metadata changed during verification")
        problem = _baseline_problem(
            provenance, metadata["diagnostics"], inputs
        )
        if problem:
            note = problem
            checks = frame = None
        else:
            note = (
                "Verified the run inputs, scenario receipts and check tables."
            )
    frame, frame_note = _run_frame(digest, frame)
    items = _items(checks, frame, review)
    if legacy:
        # Keep diagnostic readings visible without issuing any verdicts.
        for item in items.values():
            item["status"] = "unknown"
        items["G1"]["by_age"] = dict.fromkeys(COUNTS, "unknown")
    return {
        "mode": "gate",
        "passed": gate_passes(items),
        "run": identity,
        "items": items,
        "note": note + frame_note,
    }


def _diagnostic(directory: Path, name: str, *, take_up=False) -> dict:
    try:
        data = json.loads((directory / name).read_text(), parse_float=Decimal)
    except (OSError, ValueError, InvalidOperation):
        return {}
    if not isinstance(data, dict):
        return {}
    # The v4 take-up diagnostic omits both fields. If present they count.
    release = data.get("release_id")
    if not take_up or "release_id" in data:
        if not isinstance(release, str) or not release.strip():
            return {}
    if data.get("status", "available" if take_up else None) != "available":
        # An unavailable file still identifies a mixed set of releases.
        return {"release_id": release} if release else {}
    return data


def _percent(row: dict, key: str) -> float | None:
    pct = _ratio(row.get(key), 1)
    return float(pct) if pct is not None else None


def _checked_percentage(row, numerator, denominator):
    pct = _ratio(numerator, denominator)
    if pct is None:
        return None
    # The holdout may serialize the float quotient or the exact ratio
    # rounded to a float. Judge the counts themselves.
    reported = _quantity(row.get("share"))
    quotient = float(numerator) / float(denominator)
    if reported not in (_quantity(quotient), _quantity(float(pct / 100))):
        return None
    return pct


def _married_percentage(group, married):
    total = _quantity(group.get("weighted_people"))
    unknown = _quantity(group.get("weighted_people_unknown_status", 0))
    if not total or unknown != 0 or not married:
        return None
    # The v1 holdout gives the denominator and a partition of shares,
    # without a separate numerator for each marital status.
    shares = {}
    for row in group["statuses"]:
        if not isinstance(row, dict):
            return None
        label = row.get("status")
        if not isinstance(label, str) or not label or label in shares:
            return None
        pct = (
            _checked_percentage(row, row["weighted_people"], total)
            if "weighted_people" in row
            else _ratio(row.get("share"), 1)
        )
        if pct is None:
            return None
        shares[label] = pct
    if not math.isclose(math.fsum(shares.values()), 100, rel_tol=1e-15):
        return None
    return shares["married"]


def _preview_share(pct, benchmark, tolerance, source, difference):
    # Judge the build against the gate's own benchmark, so a build that
    # changes its reference cannot change what the preview tests.
    return {
        **_share(pct, benchmark, tolerance, source),
        "difference": difference,
    }


def _reference(value) -> str:
    return "none" if value is None else f"{value:.2f}%"


def release_preview(directory: Path) -> dict:
    take_up = "us_ssi_take_up.json"
    social_security = "us_ssi_social_security_holdout.json"
    structure = "us_population_structure_holdout.json"
    selection = _diagnostic(directory, take_up, take_up=True)
    overlap = _diagnostic(directory, social_security)
    population = _diagnostic(directory, structure)
    releases = {
        doc["release_id"]
        for doc in (selection, overlap, population)
        if "release_id" in doc
    }
    if len(releases) > 1:
        release_id = "Mixed release IDs"
        selection = overlap = population = {}
    else:
        release_id = next(iter(releases), directory.name)
    bands = selection.get("age_bands", [])
    selected = {
        "18-64": _one(bands, age_band="18_64"),
        "65+": _one(bands, age_band="65_plus"),
    }
    counts = _counts(
        {
            k: _quantity(v.get("selected_recipient_weight"))
            for k, v in selected.items()
        },
        COUNTS,
        f"{take_up} / {COUNT_SOURCE}",
    )
    targets = _display(
        {k: _number(v.get("target")) for k, v in selected.items()}
    ).replace("<br>", ", ")
    counts["difference"] = (
        "Take-up counts selected recipients on the build’s weights, against "
        f"the build’s own targets ({targets}). The gate counts people with a "
        "positive simulated 2026 SSI payment."
    )
    marital = population.get("marital_status_65_plus")
    if not isinstance(marital, dict):
        marital = {}
    all_sexes = _one(marital.get("by_sex", []), sex="all")
    benchmark = marital.get("benchmark")
    reference = (
        benchmark.get("source") if isinstance(benchmark, dict) else None
    ) or "its ACS benchmark"
    period = overlap.get("period", "the release year")
    older = _one(overlap.get("age_bands", []), age_band="65_plus")
    married = _one(all_sexes.get("statuses", []), status="married")
    items = {
        "G1": counts,
        "G3": _preview_share(
            _checked_percentage(
                older,
                older.get("weighted_concurrent_recipients"),
                older.get("weighted_ssi_recipients"),
            ),
            OVERLAP_PCT,
            OVERLAP_TOLERANCE_PP,
            f"{social_security} / {OVERLAP_SOURCE}",
            f"The build counts annual SSI and Social Security in {period} "
            "and compares them with its own reference "
            f"({_reference(_percent(older, 'benchmark_share'))}). "
            "The gate checks Social Security in the frame among people with "
            "simulated 2026 SSI.",
        ),
        "G4": _preview_share(
            _married_percentage(all_sexes, married),
            MARRIED_PCT,
            MARRIED_TOLERANCE_PP,
            f"{structure} / {MARRIED_SOURCE}",
            f"The build compares its married share with {reference} "
            f"({_reference(_percent(married, 'benchmark_share'))}). "
            "The gate counts A_MARITL codes 1–3 in the frame.",
        ),
    }
    return {
        "mode": "preview",
        "passed": None,
        "items": items,
        "note": f"{release_id}. Only a verified rerun can pass the gate.",
    }


def _display(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, dict):
        return "<br>".join(
            f"{age} · {count:,.0f}" if count is not None else f"{age} —"
            for age, count in value.items()
        )
    if isinstance(value, list):
        return " or ".join(value)
    if isinstance(value, str):
        return value.replace("|", r"\|")
    return f"{value:.2f}%"


def markdown(report: dict) -> str:
    title = {
        "gate": "SSI gate — " + ("pass" if report["passed"] else "fail"),
        "preview": "Microcosm release preview",
        "archive": "SSI gate — archived checks only",
    }[report["mode"]]
    lines = [f"# {title}", "", report["note"], ""]
    if "run" in report:
        run = report["run"]
        lines.extend(
            [
                f"Run `{run['directory']}` · {run['analysis_year']} "
                f"· {run['bundle_id']} "
                f"· metadata SHA-256 `{run['metadata_sha256']}`",
                "",
            ]
        )
    if report["mode"] != "preview":
        lines.extend(["G2 and G5 use the $10,000 / $20,000 reform.", ""])
    lines.extend(
        [
            "| Item | Result | Measured | Benchmark | Limit | Source |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for key, item in report["items"].items():
        limit = item["threshold"]
        if key == "G1":
            limit = f"±{limit}% per age group"
        elif key in ("G2", "G5"):
            limit = f"<{limit}%"
        elif "threshold_unit" in item:
            limit = f"±{limit} {item['threshold_unit']}"
        lines.append(
            f"| {key} {ITEMS[key]} | {item['status']} | "
            f"{_display(item['measured'])} | {_display(item['benchmark'])} | "
            f"{limit} | {_display(item['source'])} |"
        )
    for key, item in report["items"].items():
        if "difference" in item:
            lines.extend(["", f"**{key}** {item['difference']}"])
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("run_dir", nargs="?", type=Path)
    modes.add_argument(
        "--release-holdouts", type=Path, help="Preview a build."
    )
    modes.add_argument(
        "--archived-checks",
        type=Path,
        help="Inspect archived check tables without a run. Cannot pass.",
    )
    parser.add_argument("--checks-dir", type=Path)
    parser.add_argument("--frame", type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args(argv)
    if args.out_dir:
        # Invalidate any prior decision before even checking the inputs.
        for name in ("gate.json", "gate.md"):
            (args.out_dir / name).unlink(missing_ok=True)
    if args.run_dir:
        if not args.checks_dir or not args.out_dir:
            parser.error("RUN_DIR requires --checks-dir and --out-dir")
        try:
            report = evaluate_gate(
                args.run_dir, args.checks_dir, args.frame, args.review
            )
        except (OSError, ValueError) as error:
            parser.error(str(error))
    elif args.checks_dir or args.review:
        parser.error("--checks-dir and --review require RUN_DIR")
    elif args.release_holdouts:
        if args.frame:
            parser.error(
                "--release-holdouts uses only the release diagnostics"
            )
        report = release_preview(args.release_holdouts)
    else:
        report = {
            "mode": "archive",
            "passed": False,
            "items": _items(args.archived_checks, args.frame, None),
            "note": (
                f"Unverified tables from {args.archived_checks}. "
                "Verifying the fingerprint requires the original run files. "
                "This report cannot approve a run."
            ),
        }
    table = markdown(report)
    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "gate.md").write_text(table)
        (args.out_dir / "gate.json").write_text(
            json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False)
            + "\n"
        )
    print(table, end="")
    return 1 if report["passed"] is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
