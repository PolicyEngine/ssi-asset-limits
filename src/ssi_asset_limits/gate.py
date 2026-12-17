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
import json
import math
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from .admin_checks import (
    REFORMS,
    SSA_WITH_SOCIAL_SECURITY,
    compute_checks,
    legacy_checks,
    unique_ids,
    weight_sum,
    write_checks,
)
from .comparators import (
    SSA_FEDERAL_PAYMENT_RECIPIENTS_DEC_2024,
    SSA_SSI_MONTHLY_DEC_2024_LABEL,
)
from .microcosm_chunks import person_entity_id_column
from .microcosm_run import _certified_release, sha256_file
from .run_receipt import (
    METADATA_FILE,
    RECEIPT_FILE,
    LegacyRun,
    RunBusy,
    VerifiedRun,
    open_run,
    run_lock,
    sha256_bytes,
)
from .run_validation import verify_workers
from .strict_io import load_json_bytes, read_csv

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
        # A review is a first-line text verdict. Structured input must also
        # parse unambiguously, and cannot substitute a nested verdict.
        raw = path.read_bytes()
        if path.suffix.lower() == ".json" or raw.lstrip().startswith(b"{"):
            load_json_bytes(raw, str(path))
        first = raw.decode().partition("\n")[0].rstrip("\r")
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


def married_share_pct(
    frame: Path | None, run: VerifiedRun | None = None
) -> Fraction | None:
    if frame is None or not frame.is_file():
        return None
    try:
        with pd.HDFStore(frame, "r") as store:
            people = _columns(
                store,
                "person",
                [
                    "person_id",
                    "age",
                    "A_MARITL",
                    "person_household_id",
                    "household_id",
                ],
            )
            households = _columns(
                store, "household", ["household_id", "household_weight"]
            )
        if run is not None:
            for name, column, source in (
                ("persons.csv.gz", "person_id", people),
                ("households.csv.gz", "household_id", households),
            ):
                assembled = run.table(name, usecols=[column])
                if unique_ids(assembled, column, name) != unique_ids(
                    source, column, "certified frame"
                ):
                    return None
        if (
            not np.isfinite(people["age"]).all()
            or (people["age"] < 0).any()
            or households["household_id"].isna().any()
            or households["household_id"].duplicated().any()
        ):
            return None
        older = people.loc[people["age"] >= 65]
        # Map household weights without widening float32. weight_sum needs
        # the shortest decimal representation at the frame's precision.
        key = person_entity_id_column(older, "household")
        by_id = households.set_index("household_id")["household_weight"]
        weights = older[key].map(by_id).to_numpy()
        if weights.dtype.kind not in "iuf":
            return None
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
            checks[Path(name).stem]
            if isinstance(checks, dict)
            else read_csv(checks / name, dtype=str, keep_default_na=False)
        )
        columns = set(data.columns)
        if (
            not data.columns.is_unique
            or not required <= columns <= required | OPTIONAL_COLUMNS[name]
        ):
            return {}
        for row in data.to_dict(orient="records"):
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
    except (OSError, ValueError, KeyError, csv.Error):
        return {}
    return result


def _reconcile(tables, current, erased, reporting) -> None:
    """Check the shared denominators before using any generated measurement."""
    bands = tuple(SSA_WITH_SOCIAL_SECURITY)
    baseline = [("current_law", band) for band in bands]
    reforms = [(scenario, band) for scenario in REFORMS for band in bands]
    # Generated tables have a fixed row order. A label swap must also fail
    # when two age bands happen to have equal weights.
    if (
        list(current) != baseline
        or list(erased) != reforms
        or list(reporting) != baseline + reforms
    ):
        raise ValueError("Incomplete or inconsistent scenario and age bands")
    totals = {key: value[0] for key, value in reporting.items()}
    if any(
        total != totals[key]
        for table in (current, erased)
        for key, (total, _) in table.items()
    ):
        raise ValueError("Inconsistent recipient denominators")
    for name, column in (
        ("new_recipient_decomposition", "model_new_recipients"),
        ("new_recipients_by_marital_status", "new_recipients"),
    ):
        table = tables[name].set_index(["scenario", "age_band"])
        expected = {key: totals[key] for key in reforms}
        if name == "new_recipients_by_marital_status":
            for scenario in REFORMS:
                expected[scenario, "All ages"] = sum(
                    totals[scenario, band] for band in bands
                )
        if (
            not table.index.is_unique
            or table[column].map(_quantity).to_dict() != expected
        ):
            raise ValueError(f"Inconsistent recipient denominators in {name}")


def _items(
    checks: Path | dict | None,
    frame: Path | None,
    review: Path | None,
    run: VerifiedRun | None = None,
):
    current = _table(checks, SOCIAL_SECURITY_TABLE)
    erased_table = _table(checks, ERASED_TABLE)
    reporting_table = _table(checks, REPORTING_TABLE)
    if isinstance(checks, dict):
        _reconcile(checks, current, erased_table, reporting_table)
    adult, _ = current.get(("current_law", "18-64"), (None, None))
    older, overlap = current.get(("current_law", "65 or older"), (None, None))
    counts = {"18-64": adult, "65+": older}
    _, erased = erased_table.get(("ten_twenty", "65 or older"), (None, None))
    _, reporting = reporting_table.get(("ten_twenty", "18-64"), (None, None))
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
            married_share_pct(frame, run),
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


def _baseline_problem(run: VerifiedRun) -> str:
    """Require the certified US default and one worker per scenario."""
    provenance = run.metadata["provenance"]
    diagnostics = run.metadata["diagnostics"]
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
    try:
        bundle = verify_workers(run)
    except ValueError as error:
        return str(error)
    if bundle != (release.bundle_id, release.source_sha256):
        return "Manifest SHA-256 disagrees with the certified US bundle."
    return ""


def _run_frame(
    digest: str | None, frame: Path | None
) -> tuple[Path | None, str]:
    """Only project G4 columns once we know this is the run's frame."""
    if frame is None or not frame.is_file():
        return None, (
            " No frame available. Cannot verify population coverage. "
            "G4 is unknown and approval is impossible."
        )
    if not digest:
        return None, " G4 is unknown. The run records no dataset SHA-256."
    if sha256_file(frame) != digest:
        return None, " G4 is unknown. The frame SHA-256 differs from the run."
    return frame, ""


def _run_report(
    run_dir: Path,
    run: VerifiedRun | None,
    frame: Path | None,
    review: Path | None,
    out_dir: Path | None,
) -> dict:
    if run is None:
        raw = (run_dir / METADATA_FILE).read_bytes()
        metadata = load_json_bytes(raw, METADATA_FILE)
        if not isinstance(metadata, dict) or not isinstance(
            metadata.get("provenance"), dict
        ):
            raise ValueError("Invalid legacy run metadata")
        tables = legacy_checks(run_dir, metadata)
        note = "Unverified legacy run. Rerun to produce run_receipt.json."
    else:
        raw = run.data[METADATA_FILE]
        metadata = run.metadata
        problem = _baseline_problem(run)
        if problem:
            tables = frame = None
            note = problem
        else:
            tables = compute_checks(run)
            note = "Verified run and worker receipts. Recomputed the checks."
    provenance = metadata["provenance"]
    identity = {
        "directory": str(run_dir),
        "metadata_sha256": sha256_bytes(raw),
        "receipt_sha256": sha256_file(run_dir / RECEIPT_FILE) if run else None,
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
    if tables is not None:
        frame, frame_note = _run_frame(identity["dataset_sha256"], frame)
        note += frame_note
    items = _items(tables, frame, review, run)
    if frame is not None and items["G4"]["status"] == "unknown":
        note += " Could not verify frame population coverage or G4 inputs."
    if run is None:
        for item in items.values():
            item["status"] = "unknown"
        items["G1"]["by_age"] = dict.fromkeys(COUNTS, "unknown")
    if out_dir is not None and tables is not None:
        write_checks(tables, out_dir)
    return {
        "mode": "gate",
        "passed": gate_passes(items),
        "run": identity,
        "items": items,
        "note": note,
    }


def evaluate_gate(
    run_dir: Path,
    frame: Path | None = None,
    review: Path | None = None,
    *,
    out_dir: Path | None = None,
) -> dict:
    try:
        with open_run(run_dir) as run:
            return _run_report(run_dir, run, frame, review, out_dir)
    except LegacyRun:
        # open_run releases its lock when no receipt exists. Reacquire it
        # before any diagnostic reads. This path can never return approval.
        with run_lock(run_dir, exclusive=False):
            return _run_report(run_dir, None, frame, review, out_dir)


def _diagnostic(directory: Path, name: str, *, take_up=False) -> dict:
    try:
        raw = (directory / name).read_bytes()
        # Validate once with the shared reader, then recover decimal digits
        # from those same bytes for comparisons at the inclusive limits.
        load_json_bytes(raw, name)
        data = json.loads(raw, parse_float=Decimal)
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


def _same_total(total, parts) -> bool:
    # Components and totals can be rounded independently in a release.
    return abs(total - sum(parts)) <= total / 10**15


def _age_bands(diagnostic: dict, *, take_up=False) -> dict:
    bounds = {"under_18": (0, 17), "18_64": (18, 64), "65_plus": (65, None)}
    rows = diagnostic.get("age_bands")
    if not isinstance(rows, list):
        return {}
    bands = {}
    selected = []
    for row in rows:
        label = row.get("age_band") if isinstance(row, dict) else None
        if not isinstance(label, str) or label not in bounds or label in bands:
            return {}
        lower, upper = bounds[label]
        if (
            isinstance(row.get("minimum_age"), bool)
            or row.get("minimum_age", lower) != lower
            or row.get("maximum_age", upper) != upper
        ):
            return {}
        bands[label] = row
        if take_up:
            weight = _quantity(row.get("selected_recipient_weight"))
            floor = _quantity(row.get("reporter_candidate_floor", 0))
            capacity = _quantity(row.get("candidate_capacity", weight))
            if (
                None in (weight, floor, capacity)
                or not floor <= weight <= capacity
            ):
                return {}
            selected.append(weight)
    if take_up and "selected_recipient_weight_total" in diagnostic:
        total = _quantity(diagnostic["selected_recipient_weight_total"])
        if total is None or not _same_total(total, selected):
            return {}
    return bands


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


def _marital_shares(group: dict) -> dict:
    total = _quantity(group.get("weighted_people"))
    unknown = _quantity(group.get("weighted_people_unknown_status", 0))
    if (
        not total
        or unknown != 0
        or not isinstance(group.get("statuses"), list)
    ):
        return {}
    # The v1 holdout gives the denominator and a partition of shares,
    # without a separate numerator for each marital status.
    shares = {}
    for row in group["statuses"]:
        if not isinstance(row, dict):
            return {}
        label = row.get("status")
        if not isinstance(label, str) or not label or label in shares:
            return {}
        pct = (
            _checked_percentage(row, row["weighted_people"], total)
            if "weighted_people" in row
            else _ratio(row.get("share"), 1)
        )
        if pct is None:
            return {}
        shares[label] = pct
    return shares if _same_total(100, shares.values()) else {}


def _married_percentage(groups, all_sexes):
    shares = _marital_shares(all_sexes)
    if "married" not in shares:
        return None
    if len(groups) == 1:
        return shares["married"]
    # Where the release breaks the population down by sex, both the total
    # and the people in each marital status must add up to the all-sex row.
    parts = [_one(groups, sex=sex) for sex in ("male", "female")]
    splits = [_marital_shares(group) for group in parts]
    if len(groups) != 3 or any(s.keys() != shares.keys() for s in splits):
        return None
    total = _quantity(all_sexes["weighted_people"])
    weights = [_quantity(group["weighted_people"]) for group in parts]
    if not _same_total(total, weights):
        return None
    for label, pct in shares.items():
        counts = (w * s[label] for w, s in zip(weights, splits))
        if not _same_total(total * pct, counts):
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
    bands = _age_bands(selection, take_up=True)
    selected = {
        "18-64": bands.get("18_64", {}),
        "65+": bands.get("65_plus", {}),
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
    groups = marital.get("by_sex", [])
    all_sexes = _one(groups, sex="all")
    benchmark = marital.get("benchmark")
    reference = (
        benchmark.get("source") if isinstance(benchmark, dict) else None
    ) or "its ACS benchmark"
    period = overlap.get("period", "the release year")
    older = _age_bands(overlap).get("65_plus", {})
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
            _married_percentage(groups, all_sexes),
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
    parser.add_argument("--frame", type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args(argv)
    if args.out_dir:
        # Invalidate any prior decision before even checking the inputs.
        for name in ("gate.json", "gate.md"):
            (args.out_dir / name).unlink(missing_ok=True)
    if args.run_dir:
        if not args.out_dir:
            parser.error("RUN_DIR requires --out-dir")
        try:
            report = evaluate_gate(
                args.run_dir, args.frame, args.review, out_dir=args.out_dir
            )
        except (OSError, ValueError, RunBusy, csv.Error) as error:
            parser.error(str(error))
    elif args.review:
        parser.error("--review requires RUN_DIR")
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
