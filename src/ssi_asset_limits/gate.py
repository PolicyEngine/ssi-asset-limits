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
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from .admin_checks import SSA_WITH_SOCIAL_SECURITY, verify_run_fingerprint
from .comparators import (
    SSA_FEDERAL_PAYMENT_RECIPIENTS_DEC_2024,
    SSA_SSI_MONTHLY_DEC_2024_LABEL,
)
from .microcosm_chunks import dataset_person_weights
from .microcosm_run import sha256_file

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
    except (TypeError, ValueError):
        return None
    if math.isfinite(number) and 0 <= number <= maximum:
        return number
    return None


def _status(
    measured, benchmark, tolerance, *, relative=False, inclusive=True
) -> str:
    if measured is None or benchmark is None:
        return "unknown"
    # Compare decimal inputs at the stated bounds without rounding the data.
    target = Decimal(str(benchmark))
    limit = Decimal(tolerance)
    if relative:
        if target <= 0:
            return "unknown"
        limit *= target / 100
    distance = abs(Decimal(str(measured)) - target)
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
        "measured": measured,
        "benchmark": benchmark,
        "threshold": COUNT_TOLERANCE_PCT,
        "threshold_unit": "relative %",
        "source": source,
    }


def _share(measured, benchmark, tolerance, source, inclusive=True) -> dict:
    return {
        "status": _status(measured, benchmark, tolerance, inclusive=inclusive),
        "unit": "percent",
        "measured": measured,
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


def married_share_pct(frame: Path | None) -> float | None:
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
    except (KeyError, ValueError, TypeError):
        return None
    if (
        not np.isfinite(weights).all()
        or (weights < 0).any()
        or weights.sum() <= 0
        or codes.isna().any()
    ):
        return None
    married = codes.isin([1, 2, 3]).to_numpy()
    return _number(100 * weights[married].sum() / weights.sum(), 100)


def _one(rows, **filters) -> dict:
    """Missing or ambiguous rows cannot establish a measurement."""
    matches = [
        row
        for row in rows or []
        if isinstance(row, dict)
        and all(row.get(key) == value for key, value in filters.items())
    ]
    return matches[0] if len(matches) == 1 else {}


def _table(directory: Path | None, name: str) -> list[dict]:
    if directory is None or not (directory / name).is_file():
        return []
    with (directory / name).open(newline="") as file:
        return list(csv.DictReader(file))


def _new_share(directory, name, band, denominator):
    row = _one(_table(directory, name), age_band=band, scenario="ten_twenty")
    # admin_checks writes zero for a share with no new recipients.
    if not _number(row.get(denominator)):
        return None
    return _number(row.get("share_pct"), 100)


def _items(checks: Path | None, frame: Path | None, review: Path | None):
    rows = _table(checks, SOCIAL_SECURITY_TABLE)
    adults = _one(rows, age_band="18-64")
    older = _one(rows, age_band="65 or older")
    counts = {
        "18-64": _number(adults.get("policyengine_recipients")),
        "65+": _number(older.get("policyengine_recipients")),
    }
    overlap = _number(older.get("policyengine_share_pct"), 100)
    return {
        "G1": _counts(
            counts, COUNTS, f"{SOCIAL_SECURITY_TABLE} / {COUNT_SOURCE}"
        ),
        "G2": _share(
            _new_share(checks, ERASED_TABLE, "65 or older", "new_recipients"),
            0,
            ERASED_LIMIT_PCT,
            ERASED_TABLE,
            inclusive=False,
        ),
        "G3": _share(
            overlap if counts["65+"] else None,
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
            _new_share(checks, REPORTING_TABLE, "18-64", "recipients"),
            0,
            REPORTING_LIMIT_PCT,
            REPORTING_TABLE,
            inclusive=False,
        ),
        "G6": _review(review),
    }


def _run_frame(run_dir: Path, frame: Path | None) -> tuple[Path | None, str]:
    """Use the frame only when the run records its SHA-256 and it matches."""
    if frame is None or not frame.is_file():
        return None, ""
    path = run_dir / "run_metadata.json"
    metadata = json.loads(path.read_text()) if path.is_file() else {}
    digest = (metadata.get("provenance") or {}).get("dataset_sha256")
    if not digest:
        return None, " G4 is unknown. The run records no dataset SHA-256."
    # Hash the original bytes in a stream. Only project the G4 columns
    # into memory once we know this is the run's frame.
    if sha256_file(frame) != digest:
        return None, " G4 is unknown. The frame SHA-256 differs from the run."
    return frame, ""


def evaluate_gate(
    run_dir: Path,
    checks_dir: Path,
    frame: Path | None = None,
    review: Path | None = None,
) -> dict:
    try:
        verify_run_fingerprint(checks_dir, run_dir)
    except FileNotFoundError as error:
        note = f"Cannot verify checks. Missing {error.filename}."
        checks = None
    else:
        note = f"Verified the check fingerprint against {run_dir}."
        checks = checks_dir
    frame, frame_note = _run_frame(run_dir, frame)
    items = _items(checks, frame, review)
    note += frame_note
    return {
        "mode": "gate",
        "passed": gate_passes(items),
        "items": items,
        "note": note,
    }


def _diagnostic(directory: Path, name: str) -> dict:
    path = directory / name
    data = json.loads(path.read_text()) if path.is_file() else None
    return data if isinstance(data, dict) else {}


def _percent(row: dict, key: str) -> float | None:
    fraction = _number(row.get(key), 1)
    if fraction is None:
        return None
    return float(100 * Decimal(str(fraction)))


def _preview_share(row, benchmark, tolerance, source, difference):
    # Judge the build against the gate's own benchmark, so a build that
    # changes its reference cannot change what the preview tests.
    return {
        **_share(_percent(row, "share"), benchmark, tolerance, source),
        "difference": difference,
    }


def _reference(value) -> str:
    return "none" if value is None else f"{value:.2f}%"


def release_preview(directory: Path) -> dict:
    take_up = "us_ssi_take_up.json"
    social_security = "us_ssi_social_security_holdout.json"
    structure = "us_population_structure_holdout.json"
    bands = _diagnostic(directory, take_up).get("age_bands", [])
    selected = {
        "18-64": _one(bands, age_band="18_64"),
        "65+": _one(bands, age_band="65_plus"),
    }
    counts = _counts(
        {
            k: _number(v.get("selected_recipient_weight"))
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
    overlap = _diagnostic(directory, social_security)
    population = _diagnostic(directory, structure)
    marital = population.get("marital_status_65_plus") or {}
    all_sexes = _one(marital.get("by_sex", []), sex="all")
    reference = (marital.get("benchmark") or {}).get(
        "source", "its ACS benchmark"
    )
    period = overlap.get("period", "the release year")
    older = _one(overlap.get("age_bands", []), age_band="65_plus")
    married = _one(all_sexes.get("statuses", []), status="married")
    items = {
        "G1": counts,
        "G3": _preview_share(
            older,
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
            married,
            MARRIED_PCT,
            MARRIED_TOLERANCE_PP,
            f"{structure} / {MARRIED_SOURCE}",
            f"The build compares its married share with {reference} "
            f"({_reference(_percent(married, 'benchmark_share'))}). "
            "The gate counts A_MARITL codes 1–3 in the frame.",
        ),
    }
    release_id = population.get("release_id") or overlap.get("release_id")
    return {
        "mode": "preview",
        "passed": None,
        "items": items,
        "note": (
            f"{release_id or directory.name}. "
            "Only a verified rerun can pass the gate."
        ),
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
    if args.run_dir:
        if not args.checks_dir or not args.out_dir:
            parser.error("RUN_DIR requires --checks-dir and --out-dir")
        try:
            report = evaluate_gate(
                args.run_dir, args.checks_dir, args.frame, args.review
            )
        except ValueError as error:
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
        (args.out_dir / "gate.json").write_text(
            json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False)
            + "\n"
        )
        (args.out_dir / "gate.md").write_text(table)
    print(table, end="")
    return 1 if report["passed"] is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
