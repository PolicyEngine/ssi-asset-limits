"""Turn a microsimulation run's person and household tables into app data.

A run directory holds the outputs of one execution of all scenarios on one
population (see ``microcosm_run``):

- ``persons.csv.gz``: one row per person with ``person_id``,
  ``household_id``, ``person_weight``, ``age``, ``ssi_countable_resources``
  and, for every scenario ``s``, ``ssi_<s>``, ``in_poverty_<s>`` and
  ``in_deep_poverty_<s>``.
- ``households.csv.gz``: one row per household with ``household_id``,
  ``household_weight`` and, for every scenario, ``household_net_income_<s>``,
  ``snap_<s>`` and ``income_tax_<s>``.
- ``run_metadata.json``: provenance written by the runner.

Every figure published here is a weighted sum or share over these rows; none
is scaled from another run.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from . import admin_checks, microcosm_run
from .calculators import CBPP_AGE_GROUPS, RESOURCE_BINS
from .comparators import (
    CBPP_CITATION,
    CBPP_DATA_YEAR,
    CBPP_NEW_BENEFICIARIES,
    CBPP_URL,
    OACT_LETTERS,
    SSA_FEDERAL_PAYMENT_RECIPIENTS_DEC_2024,
    SSA_SSI_MONTHLY_DEC_2024_LABEL,
    SSA_SSI_MONTHLY_DEC_2024_URL,
)
from .microcosm_run import code_state, is_flag
from .precision import scenario_precision
from .run_receipt import (
    RECEIPT_FILE,
    RESTORE,
    VerifiedRun,
    expected_chunks,
    open_run,
    sha256_path,
)
from .run_validation import verify_workers

BASELINE = "baseline"


@dataclass(frozen=True)
class ScenarioSpec:
    key: str
    label: str
    individual_limit: float | None
    couple_limit: float | None


SCENARIOS = [
    ScenarioSpec("ten_twenty", "$10,000 / $20,000 limits", 10_000, 20_000),
    ScenarioSpec("no_limit", "No limit", None, None),
]

AGE_LABELS = {
    "children_under_18": "Under 18",
    "adults_18_64": "18 to 64",
    "elderly_65_plus": "65 and over",
}


def _cbpp_residual(scenario: str) -> int:
    rows = CBPP_NEW_BENEFICIARIES[scenario]
    return (
        rows["total_all_ages"]
        - rows["children_under_18"]
        - rows["adults_18_64"]
    )


CBPP_NOTES = {
    ("ten_twenty", "elderly_65_plus"): (
        "CBPP did not publish this row (sample too small); its total less "
        f"its other rows leaves about {_cbpp_residual('ten_twenty'):,}, but "
        "its rows may not sum."
    ),
}


def _age_mask(age: pd.Series, lower: float | None, upper: float | None):
    mask = pd.Series(True, index=age.index)
    if lower is not None:
        mask &= age >= lower
    if upper is not None:
        mask &= age < upper
    return mask


def _wsum(weights: pd.Series, values) -> float:
    return float(np.dot(weights.to_numpy(), np.asarray(values, dtype=float)))


def _flag(values: pd.Series) -> pd.Series:
    """A poverty flag as booleans; refuses anything but true/false or 0/1."""
    if not is_flag(values):
        raise ValueError(f"{values.name} is not a true/false flag")
    return values.astype(bool)


def scenario_summary(
    persons: pd.DataFrame, households: pd.DataFrame, key: str
) -> list[dict]:
    """Headline metrics for one reform scenario against the baseline."""

    w = persons["person_weight"]
    base_ssi = persons[f"ssi_{BASELINE}"]
    ref_ssi = persons[f"ssi_{key}"]
    change = ref_ssi - base_ssi
    gainers = change > 0
    base_rec = base_ssi > 0
    ref_rec = ref_ssi > 0
    hw = households["household_weight"]

    def hdiff(column: str) -> float:
        return _wsum(
            hw,
            households[f"{column}_{key}"] - households[f"{column}_{BASELINE}"],
        )

    gain_weight = float(w[gainers].sum())
    base_pov = _flag(persons[f"in_poverty_{BASELINE}"])
    ref_pov = _flag(persons[f"in_poverty_{key}"])
    base_deep = _flag(persons[f"in_deep_poverty_{BASELINE}"])
    ref_deep = _flag(persons[f"in_deep_poverty_{key}"])
    total_weight = float(w.sum())

    rows = [
        (
            "annual_ssi_cost",
            "Added federal SSI, 2026",
            _wsum(w, change),
            "currency",
        ),
        (
            "new_recipients",
            "New SSI recipients",
            _wsum(w, ~base_rec & ref_rec),
            "people",
        ),
        (
            "average_gain",
            "Average gain per person who gains",
            0.0
            if gain_weight == 0
            else _wsum(w[gainers], change[gainers]) / gain_weight,
            "currency",
        ),
        (
            "people_lifted_from_poverty",
            "People moved above the SPM poverty line",
            _wsum(w, base_pov & ~ref_pov),
            "people",
        ),
        (
            "poverty_rate_reduction",
            "Fall in the SPM poverty rate",
            (_wsum(w, base_pov) - _wsum(w, ref_pov)) / total_weight,
            "rate",
        ),
        (
            "deep_poverty_rate_reduction",
            "Fall in the deep poverty rate",
            (_wsum(w, base_deep) - _wsum(w, ref_deep)) / total_weight,
            "rate",
        ),
        (
            "baseline_recipients",
            "SSI recipients, current law",
            _wsum(w, base_rec),
            "people",
        ),
        (
            "reform_recipients",
            "SSI recipients after the change",
            _wsum(w, ref_rec),
            "people",
        ),
        (
            "net_fiscal_cost",
            "Change in household net income",
            hdiff("household_net_income"),
            "currency",
        ),
        ("snap_change", "Change in SNAP benefits", hdiff("snap"), "currency"),
        (
            "income_tax_change",
            "Change in income tax",
            hdiff("income_tax"),
            "currency",
        ),
    ]
    return [
        {"metric": m, "label": label, "value": float(v), "unit": unit}
        for m, label, v, unit in rows
    ]


def scenario_by_age(persons: pd.DataFrame, key: str) -> list[dict]:
    """New recipients and added SSI by age group, with CBPP's figures."""

    w = persons["person_weight"]
    base_ssi = persons[f"ssi_{BASELINE}"]
    ref_ssi = persons[f"ssi_{key}"]
    new = (base_ssi <= 0) & (ref_ssi > 0)
    change = ref_ssi - base_ssi
    cbpp = CBPP_NEW_BENEFICIARIES.get(key, {})
    rows = []
    for group, _, lower, upper in CBPP_AGE_GROUPS:
        mask = _age_mask(persons["age"], lower, upper)
        rows.append(
            {
                "age_group": group,
                "label": AGE_LABELS[group],
                "new_recipients": _wsum(w, new & mask),
                "annual_ssi_cost": _wsum(w, change.where(mask, 0.0)),
                "cbpp_new_beneficiaries": cbpp.get(group),
                "cbpp_note": CBPP_NOTES.get((key, group), ""),
            }
        )
    rows.append(
        {
            "age_group": "total_all_ages",
            "label": "All ages",
            "new_recipients": _wsum(w, new),
            "annual_ssi_cost": _wsum(w, change),
            "cbpp_new_beneficiaries": cbpp.get("total_all_ages"),
            "cbpp_note": "",
        }
    )
    return rows


def scenario_resource_bins(persons: pd.DataFrame, key: str) -> list[dict]:
    """Added SSI by each person's own countable resources under current law."""

    w = persons["person_weight"]
    resources = persons["ssi_countable_resources"]
    change = persons[f"ssi_{key}"] - persons[f"ssi_{BASELINE}"]
    memberships = np.zeros(len(persons), dtype=int)
    rows = []
    for resource_bin in RESOURCE_BINS:
        mask = resource_bin.mask(resources)
        memberships += mask.to_numpy(dtype=bool, na_value=False)
        people = _wsum(w, mask)
        added = _wsum(w, change.where(mask, 0.0))
        rows.append(
            {
                "resource_bin": resource_bin.label,
                "people": people,
                "ssi_increase": added,
                "average_gain": 0.0 if people == 0 else added / people,
            }
        )
    if (memberships != 1).any():
        raise ValueError("each person must belong to exactly one resource bin")
    return rows


def baseline_by_age(persons: pd.DataFrame) -> dict:
    """Current-law SSI recipients by age, next to SSA's December 2024 count."""

    w = persons["person_weight"]
    base_ssi = persons[f"ssi_{BASELINE}"]
    rows = []
    for group, _, lower, upper in CBPP_AGE_GROUPS:
        mask = _age_mask(persons["age"], lower, upper)
        rows.append(
            {
                "age_group": group,
                "label": AGE_LABELS[group],
                "policyengine_recipients": _wsum(w, (base_ssi > 0) & mask),
                "ssa_recipients": SSA_FEDERAL_PAYMENT_RECIPIENTS_DEC_2024[
                    group
                ],
            }
        )
    return {
        "ssa_source_label": SSA_SSI_MONTHLY_DEC_2024_LABEL,
        "ssa_source_url": SSA_SSI_MONTHLY_DEC_2024_URL,
        "by_age": rows,
        "total_recipients": _wsum(w, base_ssi > 0),
        "total_federal_ssi": _wsum(w, base_ssi),
    }


def comparators() -> dict:
    return {
        "cbpp": {
            "citation": CBPP_CITATION,
            "url": CBPP_URL,
            "data_year": CBPP_DATA_YEAR,
            "note": (
                "CBPP modeled the chance of claiming SSI or SSDI among people "
                f"with incomes low enough to qualify, using {CBPP_DATA_YEAR} "
                "SIPP data scaled to SSA's caseload by age, with couple "
                "limits twice the individual limit. Figures are rounded to "
                "the nearest 1,000."
            ),
        },
        "oact": [
            {
                **{k: v for k, v in letter.items() if k != "annual"},
                "annual": [
                    {"year": year, "billions": value}
                    for year, value in sorted(letter["annual"].items())
                ],
            }
            for letter in OACT_LETTERS
        ],
    }


PRECISION_NOTE = (
    "Ranges are the 5th to 95th percentiles of a household bootstrap with "
    "2,000 replicates. They show only how much the estimate could move if "
    "the population sample were redrawn; uncertainty in the imputed savings, "
    "the claiming flags, the weights and the rules is not included."
)


def with_precision(by_age: list[dict], precision: pd.DataFrame) -> list[dict]:
    """Attach each row's sampling range and record counts."""

    table = precision.set_index(["statistic", "age_group"])
    rows = []
    for row in by_age:
        new = table.loc[("new_recipients", row["age_group"])]
        cost = table.loc[("annual_ssi_cost", row["age_group"])]
        rows.append(
            {
                **row,
                "new_recipients_low": float(new["low"]),
                "new_recipients_high": float(new["high"]),
                "annual_ssi_cost_low": float(cost["low"]),
                "annual_ssi_cost_high": float(cost["high"]),
                "new_recipient_records": int(new["records"]),
                "new_recipient_effective_records": float(
                    new["effective_records"]
                ),
            }
        )
    return rows


# The run's own method note is kept in run_metadata.json; the page states the
# method in its own words, so the note is not republished.
UNPUBLISHED_PROVENANCE = {"method_note"}


def population_facts(persons: pd.DataFrame, households: pd.DataFrame) -> dict:
    """Size of the population file and how concentrated its weight is."""

    weights = households["household_weight"].sort_values(ascending=False)
    share = weights.cumsum() / weights.sum()
    return {
        "households": int(len(households)),
        "persons": int(len(persons)),
        "households_with_99pct_of_weight": int((share < 0.99).sum() + 1),
    }


def build_results(
    persons: pd.DataFrame, households: pd.DataFrame, metadata: dict
) -> dict:
    scenarios = []
    baseline_records = None
    for spec in SCENARIOS:
        precision = scenario_precision(persons, spec.key)
        if baseline_records is None:
            baseline_records = precision[
                precision.statistic == "baseline_recipients"
            ].set_index("age_group")
        scenarios.append(
            {
                "key": spec.key,
                "label": spec.label,
                "individual_limit": spec.individual_limit,
                "couple_limit": spec.couple_limit,
                "summary": scenario_summary(persons, households, spec.key),
                "by_age": with_precision(
                    scenario_by_age(persons, spec.key), precision
                ),
                "resource_bins": scenario_resource_bins(persons, spec.key),
            }
        )
    baseline = baseline_by_age(persons)
    for row in baseline["by_age"]:
        row["records"] = int(baseline_records.loc[row["age_group"], "records"])
    provenance = {
        key: value
        for key, value in metadata["provenance"].items()
        if key not in UNPUBLISHED_PROVENANCE
    }
    return {
        "provenance": provenance,
        "population": population_facts(persons, households),
        "precision_note": PRECISION_NOTE,
        "baseline": baseline,
        "scenarios": scenarios,
        "comparators": comparators(),
    }


def write_outputs(results: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    )
    for scenario in results["scenarios"]:
        for table in ("summary", "by_age", "resource_bins"):
            pd.DataFrame(scenario[table]).to_csv(
                out_dir / f"{scenario['key']}_{table}.csv", index=False
            )
    pd.DataFrame(results["baseline"]["by_age"]).to_csv(
        out_dir / "baseline_by_age.csv", index=False
    )


HELD_OUT_TABLES = {
    "recipients_by_fine_age": [
        "age_band",
        "policyengine_recipients",
        "ssa_recipients",
    ],
    "recipients_with_social_security": [
        "age_band",
        "policyengine_share_pct",
        "ssa_share_pct",
    ],
    "recipients_by_marital_status": [
        "marital_status",
        "ssa_category",
        "policyengine_share_pct",
        "ssa_share_pct",
    ],
    "new_recipients_by_reporting": [
        "scenario",
        "age_band",
        "recipients",
        "reporting_ssi_in_cps",
        "share_pct",
    ],
    "new_recipients_by_marital_status": [
        "scenario",
        "age_band",
        "new_recipients",
        "with_spouse",
        "share_pct",
    ],
    "children": ["measure", "records", "weighted"],
    "new_recipients_with_erased_social_security": [
        "scenario",
        "age_band",
        "new_recipients",
        "with_erased_social_security",
        "share_pct",
        "records",
        "median_reported_social_security",
    ],
}


def held_out_checks(run: VerifiedRun) -> dict:
    """Recompute from the estimate's inputs, rounding exact counts for JSON."""
    tables = admin_checks.compute_checks(run)
    return {
        name: tables[name][columns]
        .map(
            lambda value: float(value) if isinstance(value, Decimal) else value
        )
        .to_dict(orient="records")
        for name, columns in HELD_OUT_TABLES.items()
    }


def _restore_description(metadata: dict) -> str:
    households = metadata["diagnostics"]["candidate"]["households"]
    return (
        f"Reruns only the {households:,} households in which the population "
        "file set a person's CPS-reported Social Security to zero "
        "(PolicyEngine/microcosm#1178), with the benefit restored, and "
        "splices them into the published run. Claiming flags are not redrawn, "
        "so the current-law caseload falls below SSA's count; compare new "
        "recipients with each run's own current-law recipients. Microcosm "
        "has since fixed the defect in the code that builds the population "
        "file (PolicyEngine/microcosm#1186), but the published run's file "
        "still has it; the fix reaches the estimate only when Microcosm "
        "releases a file rebuilt with the corrected code and the analysis is "
        "rerun on it."
    )


def _deeming_description(metadata: dict) -> str:
    return (
        "Adds federal resource deeming (20 CFR 416.1202), as a reform, to "
        "the version of PolicyEngine-US used for the estimate. The rule is "
        "the one PolicyEngine-US released in version 2.38.14 "
        "(PolicyEngine/policyengine-us#10040), which that version predates. "
        "That version has "
        "no links from a child to their parents, so the reform treats people "
        "marked as parents in the child's tax unit and household, and their "
        "spouses, as the parents. Counting more resources removes some people "
        "from SSI today, and a higher limit lets them back in."
    )


SENSITIVITY_LABELS = {
    RESTORE: (
        "Social Security that the population file erased, restored",
        _restore_description,
    ),
    "resource_deeming": (
        "A spouse's and a parent's savings counted, as SSA does",
        _deeming_description,
    ),
}
SENSITIVITY_PROVENANCE = (
    "code_commit",
    "generated_at",
    "dataset_build_id",
    "dataset_sha256",
    "model_version",
)


def new_recipient_records(persons: pd.DataFrame, key: str) -> dict:
    """Sample records behind each age group's new recipients."""
    new = (persons[f"ssi_{BASELINE}"] <= 0) & (persons[f"ssi_{key}"] > 0)
    records = {"total_all_ages": int(new.sum())}
    for group, _, lower, upper in CBPP_AGE_GROUPS:
        in_group = new & _age_mask(persons["age"], lower, upper)
        records[group] = int(in_group.sum())
    return records


def check_sensitivity(
    persons: pd.DataFrame,
    metadata: dict,
    main_persons: pd.DataFrame,
    main_metadata: dict,
    run_dir: Path,
) -> None:
    """Require the published run's bundle and population.

    Every person must carry the published weight. A spliced rerun (one with
    a ``candidate``) may differ from the published run only in the
    households it reran.
    """

    expected_chunks(metadata)
    certified = microcosm_run.verified_bundle(main_metadata)
    if microcosm_run.verified_bundle(metadata) != certified:
        raise ValueError("sensitivity run used a different certified bundle")
    for key in (
        "dataset_sha256",
        "dataset_build_id",
        "model_version",
        "analysis_year",
    ):
        if metadata["provenance"][key] != main_metadata["provenance"][key]:
            raise ValueError(f"sensitivity run differs in {key}")
    if set(persons["person_id"]) != set(main_persons["person_id"]):
        raise ValueError("sensitivity run has different people")
    main = main_persons.set_index("person_id").sort_index()
    variant = persons.set_index("person_id").sort_index()
    if not variant["person_weight"].eq(main["person_weight"]).all():
        raise ValueError("sensitivity run has different person weights")
    diagnostics = metadata["diagnostics"]
    if diagnostics["variant"] == RESTORE:
        candidate = diagnostics.get("candidate")
        if not isinstance(candidate, dict):
            raise ValueError(f"{run_dir}: missing candidate metadata")
        workers = diagnostics["workers"]
        expected = set(microcosm_run.SCENARIOS)
        scenarios = {worker.get("scenario") for worker in workers}
        if len(workers) != len(expected) or scenarios != expected:
            raise ValueError("spliced rerun needs one worker per scenario")
        repaired = Path(diagnostics["repaired_chunk"])
        digest = microcosm_run.verify_candidate(
            repaired, candidate, main_metadata
        )
        if any(worker.get("chunk_sha256") != digest for worker in workers):
            raise ValueError("spliced rerun candidate SHA-256 mismatch")
        # Every column, flags included, may differ only in reran households.
        shared = main.columns.intersection(variant.columns)
        changed = main[shared].ne(variant[shared]).any(axis=1)
        households = set(main.loc[changed, "household_id"])
        if len(households) > candidate["households"]:
            raise ValueError(
                f"spliced rerun changes {len(households)} households, more "
                f"than the {candidate['households']} it reran"
            )
        with pd.HDFStore(repaired, "r") as store:
            reran = set(store["/household"]["household_id"])
        if not households <= reran:
            raise ValueError(
                "spliced rerun changes households it did not rerun"
            )


def _tables(run: VerifiedRun) -> tuple[pd.DataFrame, pd.DataFrame]:
    verify_workers(run)
    persons = run.table("persons.csv.gz")
    households = run.table("households.csv.gz")
    diagnostics = run.table("persons_diagnostics.csv.gz")
    microcosm_run.validate_run_frames(persons, households, diagnostics)
    if run.variant is not None:
        # Sensitivities shown beside the estimate do not run compute_checks.
        admin_checks.align_diagnostics(persons, diagnostics)
    return persons, households


def sensitivity(
    run_dir: Path,
    main_persons: pd.DataFrame,
    main_metadata: dict,
) -> dict:
    """Headline rows of one sensitivity run, for comparison on the page."""

    with open_run(run_dir) as run:
        variant = run.variant
        if variant not in SENSITIVITY_LABELS:
            raise ValueError(f"{run_dir} is not a sensitivity run")
        persons, _ = _tables(run)
        metadata = run.metadata
        check_sensitivity(
            persons, metadata, main_persons, main_metadata, run_dir
        )
        digest, _ = sha256_path(run.directory / RECEIPT_FILE)
    diagnostics = metadata["diagnostics"]
    label, describe = SENSITIVITY_LABELS[variant]
    provenance = {
        key: metadata["provenance"].get(key) for key in SENSITIVITY_PROVENANCE
    }
    provenance["variant"] = variant
    provenance["run_receipt_sha256"] = digest
    provenance["variant_source_sha256"] = diagnostics.get(
        "variant_source_sha256"
    )
    return {
        "key": variant,
        "label": label,
        "description": describe(metadata),
        "provenance": provenance,
        "baseline_by_age": baseline_by_age(persons)["by_age"],
        "scenarios": [
            {
                "key": spec.key,
                "by_age": [
                    {
                        **{
                            key: row[key]
                            for key in (
                                "age_group",
                                "label",
                                "new_recipients",
                                "annual_ssi_cost",
                            )
                        },
                        "new_recipient_records": new_recipient_records(
                            persons, spec.key
                        )[row["age_group"]],
                    }
                    for row in scenario_by_age(persons, spec.key)
                ],
            }
            for spec in SCENARIOS
        ],
    }


def publish(
    run_dir: Path,
    out_dir: Path,
    allow_variant: bool = False,
    sensitivity_dirs: list[Path] | None = None,
) -> dict:
    with open_run(run_dir) as run:
        if run.variant is not None:
            root = Path(__file__).resolve().parents[2]
            protected = {
                (root / "public/data").resolve(),
                Path("public/data").resolve(),
            }
            if not allow_variant or out_dir.resolve() in protected:
                raise ValueError(
                    f"{run_dir} is a sensitivity run ({run.variant}). "
                    "To tabulate it, pass --allow-variant and an output "
                    "directory other than public/data"
                )
        persons, households = _tables(run)
        results = build_results(persons, households, run.metadata)
        if run.variant is not None:
            provenance = results["provenance"]
            provenance["variant"] = run.variant
            source = run.metadata["diagnostics"].get("variant_source_sha256")
            if source is not None:
                provenance["variant_source_sha256"] = source
        state = code_state()
        results["published_with"] = {
            "publisher": state,
            "run_receipt_sha256": sha256_path(run.directory / RECEIPT_FILE)[0],
        }
        # A standalone splice has no single set of full-population chunks
        # with restored benefits from which to compute the held-out tables.
        if run.variant != RESTORE:
            results["held_out_checks"] = held_out_checks(run)
            results["published_with"]["admin_checks"] = state
        if sensitivity_dirs:
            results["sensitivities"] = [
                sensitivity(path, persons, run.metadata)
                for path in sensitivity_dirs
            ]
    write_outputs(results, out_dir)
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("public/data"))
    parser.add_argument("--allow-variant", action="store_true")
    parser.add_argument(
        "--sensitivity",
        type=Path,
        action="append",
        default=[],
        help="A finished sensitivity run to show beside the estimate.",
    )
    args = parser.parse_args(argv)
    publish(
        args.run_dir,
        args.out_dir,
        args.allow_variant,
        args.sensitivity,
    )


if __name__ == "__main__":
    main()
