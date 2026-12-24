import gzip
import json

import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from ssi_asset_limits.admin_checks import (
    RECEIPT_DIGEST_FILE,
    SOCIAL_SECURITY_COLUMNS,
    SSA_AGE_SHARES,
    SSA_MARITAL,
    SSA_WITH_SOCIAL_SECURITY,
    _weighted_median,
    check_reporters_take_up,
    children,
    compute_checks,
    eligible_apart_from_resources,
    load_frame_inputs,
    new_recipient_decomposition,
    new_recipients_by_marital_status,
    new_recipients_by_reporting,
    new_recipients_with_erased_social_security,
    pool_definition_check,
    recipients_by_fine_age,
    recipients_by_marital_status,
    recipients_with_social_security,
    resources_of_the_eligible,
    run_checks,
)
from ssi_asset_limits.microcosm_run import SCENARIOS
from ssi_asset_limits.run_receipt import (
    TABLES,
    LegacyRun,
    code_digest,
    open_run,
    sha256_path,
    write_receipt,
)


def toy_persons():
    """Six people chosen so every table can be checked by hand."""

    frame = pd.DataFrame(
        {
            "person_id": range(6),
            "person_weight": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "age": [16, 30, 62, 67, 72, 85],
            "ssi_countable_resources": [0, 0, 2500, 5000, 30000, 0],
            "ssi_baseline": [8000, 9000, 0, 0, 0, 7000],
            "ssi_ten_twenty": [8000, 9000, 6000, 0, 0, 7000],
            "ssi_no_limit": [8000, 9000, 6000, 0, 5000, 7000],
            "has_social_security": [False, True, False, True, True, True],
            # People 2 and 3 are a married couple; the rest live alone.
            "marital_unit_id": [0, 1, 2, 2, 4, 5],
            "marital_unit_size": [1, 1, 2, 2, 1, 1],
            "is_ssi_eligible_no_limit": [1, 1, 1, 1, 1, 1],
            "ssi_amount_if_eligible_no_limit": [9000] * 6,
            "ssi_countable_income_no_limit": [1000, 0, 3000, 2000, 4000, 2000],
            "meets_ssi_resource_test_baseline": [1, 1, 0, 0, 0, 1],
            "meets_ssi_resource_test_ten_twenty": [1, 1, 1, 1, 0, 1],
            "meets_ssi_resource_test_no_limit": [1, 1, 1, 1, 1, 1],
            "is_ssi_aged_blind_disabled_baseline": [1, 1, 1, 1, 1, 1],
            "meets_ssi_disability_criteria_baseline": [1, 1, 0, 0, 0, 0],
            # Person 3 becomes eligible at $10k/$20k but would not claim.
            "takes_up_ssi_if_eligible_baseline": [1, 1, 1, 0, 1, 1],
            # Person 2 reports SSI in the CPS but is kept off it by savings.
            "reports_ssi": [True, False, True, False, False, True],
            "social_security_erased": [False, False, True, False, True, False],
            "reported_social_security": [0, 0, 18_000, 9_000, 24_000, 0],
        }
    )
    return frame


def test_ssa_constants_are_internally_consistent():
    assert sum(share for *_, share in SSA_AGE_SHARES) == pytest.approx(
        100, abs=0.2
    )
    assert sum(SSA_MARITAL.values()) == 7_423_856
    assert sum(both for both, _ in SSA_WITH_SOCIAL_SECURITY.values()) == (
        2_548_159
    )
    assert sum(total for _, total in SSA_WITH_SOCIAL_SECURITY.values()) == (
        7_423_856
    )


def test_fine_age_bands_partition_current_recipients():
    table = recipients_by_fine_age(toy_persons())
    by_band = table.set_index("age_band")["policyengine_recipients"]
    assert by_band["15-17"] == 10
    assert by_band["30-39"] == 20
    assert by_band["80 or older"] == 60
    assert by_band.sum() == 90
    assert table["policyengine_share_pct"].sum() == pytest.approx(100)


def test_social_security_overlap_by_age():
    table = recipients_with_social_security(toy_persons()).set_index(
        "age_band"
    )
    assert table.loc["Under 18", "policyengine_with_social_security"] == 0
    assert table.loc["18-64", "policyengine_with_social_security"] == 20
    assert table.loc["65 or older", "policyengine_share_pct"] == 100
    assert table.loc["65 or older", "ssa_share_pct"] == pytest.approx(
        100 * 1_410_664 / 2_469_103
    )


def couples():
    """Complete couples and singles, with receipt that the claim flag misses.

    Units 10 and 11 are couples in which both spouses are aged, blind or
    disabled (a joint claim), but in unit 11 only one spouse receives SSI.
    """

    return pd.DataFrame(
        {
            "person_id": [1, 2, 3, 4, 5, 6, 7, 8, 9],
            "marital_unit_id": [10, 10, 11, 11, 12, 12, 13, 14, 14],
            "marital_unit_size": [2, 2, 2, 2, 2, 2, 1, 2, 2],
            "person_weight": [5.0, 5.0, 7.0, 7.0, 4.0, 4.0, 3.0, 9.0, 9.0],
            "ssi_baseline": [6000, 6000, 6000, 0, 5000, 0, 9000, 0, 0],
            "ssi_claim_is_joint_baseline_january": [1, 1, 1, 1, 0, 0, 0, 1, 1],
        }
    )


def test_marital_status_uses_the_spouses_receipt():
    table = recipients_by_marital_status(couples()).set_index("marital_status")
    recipients = table["policyengine_recipients"]
    assert recipients["No spouse"] == 3
    # Only unit 10: unit 11 files jointly but one spouse is not paid.
    assert recipients["Spouse also receives SSI"] == 10
    assert recipients["Spouse does not receive SSI"] == 7 + 4
    assert recipients.sum() == 3 + 10 + 7 + 4
    assert table["policyengine_share_pct"].sum() == pytest.approx(100)
    assert table.loc["Spouse also receives SSI", "ssa_category"] == (
        "Eligible spouse"
    )
    assert table["ssa_recipients"].sum() == sum(SSA_MARITAL.values())


def test_marital_status_rejects_units_larger_than_a_couple():
    frame = couples()
    frame.loc[6, "marital_unit_id"] = 10
    frame["marital_unit_size"] = frame.groupby("marital_unit_id")[
        "person_id"
    ].transform("size")
    with pytest.raises(ValueError, match="more than two"):
        recipients_by_marital_status(frame)


@given(
    st.lists(
        st.tuples(
            st.booleans(),
            st.booleans(),
            st.booleans(),
            st.floats(0.5, 100),
        ),
        min_size=1,
        max_size=30,
    )
)
def test_marital_categories_partition_recipients(units):
    """Each recipient lands in exactly one category; paid couples pair up."""

    rows = []
    for unit, (couple, first_paid, second_paid, weight) in enumerate(units):
        members = [first_paid, second_paid] if couple else [first_paid]
        for paid in members:
            rows.append(
                {
                    "person_id": len(rows),
                    "marital_unit_id": unit,
                    "marital_unit_size": len(members),
                    "person_weight": weight,
                    "ssi_baseline": 100 if paid else 0,
                }
            )
    persons = pd.DataFrame(rows)
    recipients = persons.loc[persons.ssi_baseline > 0, "person_weight"].sum()
    if recipients == 0:
        return
    table = recipients_by_marital_status(persons).set_index("marital_status")
    assert table["policyengine_recipients"].sum() == pytest.approx(recipients)
    both = sum(
        2 * weight for couple, a, b, weight in units if couple and a and b
    )
    assert table.loc[
        "Spouse also receives SSI", "policyengine_recipients"
    ] == pytest.approx(both)


def test_pool_and_decomposition_by_hand():
    persons = toy_persons()
    assert eligible_apart_from_resources(persons).all()
    table = new_recipient_decomposition(persons).set_index(
        ["scenario", "age_band"]
    )
    adults = table.loc[("ten_twenty", "18-64")]
    assert adults["excluded_by_resource_test"] == 30
    assert adults["admitted_by_reform"] == 30
    assert adults["model_new_recipients"] == 30
    elderly = table.loc[("ten_twenty", "65 or older")]
    assert elderly["excluded_by_resource_test"] == 90
    # Person 3 (weight 40) is admitted but has no take-up flag.
    assert elderly["admitted_by_reform"] == 40
    assert elderly["admitted_with_take_up_flag"] == 0
    assert elderly["model_new_recipients"] == 0
    removal = table.loc[("no_limit", "65 or older")]
    assert removal["admitted_by_reform"] == 90
    assert removal["admitted_with_take_up_flag"] == 50
    assert removal["model_new_recipients"] == 50
    # Admitted people who claim are exactly the model's new recipients.
    assert (
        table["admitted_with_take_up_flag"] == table["model_new_recipients"]
    ).all()


def test_pool_definition_check_flags_disagreement():
    persons = toy_persons()
    clean = pool_definition_check(persons).iloc[0]
    assert clean["paid_but_not_in_pool"] == 0
    assert clean["in_pool_but_not_paid"] == 0
    persons.loc[1, "ssi_countable_income_no_limit"] = 99_999
    broken = pool_definition_check(persons).iloc[0]
    assert broken["paid_but_not_in_pool"] == 20


def test_resource_bins_partition_each_age_band():
    table = resources_of_the_eligible(toy_persons())
    bins = table[table.own_countable_resources != "of which exactly $0"]
    for _, group in bins.groupby("age_band"):
        assert group["share_pct"].sum() == pytest.approx(100)
    zero = table[table.own_countable_resources == "of which exactly $0"]
    assert zero.set_index("age_band").loc["65 or older", "people"] == 60


def test_new_recipients_by_reporting_by_hand():
    table = new_recipients_by_reporting(toy_persons()).set_index(
        ["scenario", "age_band"]
    )
    # $10k/$20k adds person 2 (age 62, weight 30), who reports SSI.
    adults = table.loc[("ten_twenty", "18-64")]
    assert adults["recipients"] == 30
    assert adults["reporting_ssi_in_cps"] == 30
    assert adults["share_pct"] == 100
    # Current recipients: persons 0, 1, 5; persons 0 and 5 report.
    current = table.xs("current_law")
    assert current["recipients"].sum() == 10 + 20 + 60
    assert current["reporting_ssi_in_cps"].sum() == 10 + 60
    # Removal adds person 4 (age 72, weight 50), who does not report.
    assert table.loc[("no_limit", "65 or older"), "reporting_ssi_in_cps"] == 0
    assert table.loc[("no_limit", "65 or older"), "recipients"] == 50


def test_new_recipients_by_marital_status_by_hand():
    table = new_recipients_by_marital_status(toy_persons()).set_index(
        ["scenario", "age_band"]
    )
    # Person 2 (weight 30) is the only new recipient at $10k/$20k; married.
    assert table.loc[("ten_twenty", "All ages"), "new_recipients"] == 30
    assert table.loc[("ten_twenty", "All ages"), "with_spouse"] == 30
    # Removal adds persons 2 (married) and 4 (alone, weight 50).
    removal = table.loc[("no_limit", "All ages")]
    assert removal["new_recipients"] == 80
    assert removal["share_pct"] == pytest.approx(100 * 30 / 80)
    bands = table.xs("no_limit").drop(index="All ages")
    assert bands["new_recipients"].sum() == removal["new_recipients"]


def test_reporters_are_found_across_chunks_by_source_person(tmp_path):
    """A support row copies its ASEC source person's report, in any chunk."""

    def chunk(name, rows):
        person = pd.DataFrame(rows)
        for column in (
            "social_security_retirement",
            "social_security_disability",
            "social_security_survivors",
            "social_security_dependents",
        ):
            person[column] = 0.0
        path = tmp_path / name
        with pd.HDFStore(path, "w") as store:
            store.put("/person", person, format="fixed")
        return str(path)

    first = chunk(
        "a.h5",
        {
            "person_id": [1, 2],
            "person_marital_unit_id": [10, 11],
            "person_source_id": ["s1", "s2"],
            "person_support_channel": ["asec", "asec"],
            "SSI_VAL": [5000.0, 0.0],
            "SS_VAL": [0.0, 9000.0],
        },
    )
    second = chunk(
        "b.h5",
        {
            "person_id": [3, 4, 5],
            "person_marital_unit_id": [12, 12, 13],
            "person_source_id": ["s1", "s3", "s4"],
            "person_support_channel": ["puf_tax_detail"] * 3,
            # s3's ASEC row was pruned; its support row carries its report.
            "SSI_VAL": [0.0, 7000.0, 0.0],
            "SS_VAL": [0.0, 0.0, 0.0],
        },
    )
    inputs = load_frame_inputs([first, second]).set_index("person_id")
    assert inputs["reports_ssi"].to_dict() == {
        1: True,
        2: False,
        3: True,
        4: True,
        5: False,
    }
    assert inputs.loc[3, "marital_unit_size"] == 2
    # Person 2 reported 9,000 of Social Security that the frame zeroed.
    assert inputs["social_security_erased"].to_dict() == {
        1: False,
        2: True,
        3: False,
        4: False,
        5: False,
    }


def test_children_by_hand():
    persons = toy_persons()
    persons.loc[0, "ssi_countable_resources"] = 2_500
    table = children(persons).set_index("measure")
    # Person 0 is 16: disabled, but not under 15.
    assert (
        table.loc["Under 15 and meeting SSI's disability standard"]["records"]
        == 0
    )
    disabled = table.loc["Under 18 and aged, blind or disabled"]
    assert (disabled["records"], disabled["weighted"]) == (1, 10)
    assert table.loc["of which with any countable savings", "records"] == 1
    assert (
        table.loc["of which with countable savings over $2,000", "weighted"]
        == 10
    )
    assert (
        table.loc["Under 18 and receiving SSI under current law", "weighted"]
        == 10
    )


def test_new_recipients_with_erased_social_security_by_hand():
    table = new_recipients_with_erased_social_security(toy_persons())
    table = table.set_index(["scenario", "age_band"])
    # Removal adds person 2 (62, weight 30, erased 18,000) and person 4
    # (72, weight 50, erased 24,000).
    adults = table.loc[("no_limit", "18-64")]
    assert adults["with_erased_social_security"] == 30
    assert adults["records"] == 1
    assert adults["median_reported_social_security"] == 18_000
    older = table.loc[("no_limit", "65 or older")]
    assert older["share_pct"] == 100
    assert older["median_reported_social_security"] == 24_000


def test_weighted_median_uses_weights():
    values = pd.Series([1.0, 2.0, 3.0])
    assert _weighted_median(values, pd.Series([1.0, 1.0, 10.0])) == 3.0
    assert _weighted_median(values, pd.Series([10.0, 1.0, 1.0])) == 1.0
    assert _weighted_median(pd.Series([], dtype=float), pd.Series([])) == 0


def test_reporters_must_carry_the_take_up_flag():
    persons = toy_persons()
    check_reporters_take_up(persons)
    persons.loc[0, "takes_up_ssi_if_eligible_baseline"] = 0
    with pytest.raises(ValueError, match="1 CPS SSI reporters"):
        check_reporters_take_up(persons)


@pytest.fixture
def run_inputs(tmp_path):
    """Person 4 accounts for 10% of new older recipients and has erased SS."""
    people = toy_persons()
    people.loc[3:4, "person_weight"] = [90, 10]
    people.loc[3:4, "ssi_ten_twenty"] = 100
    people.loc[4, "has_social_security"] = False
    people.loc[3, "takes_up_ssi_if_eligible_baseline"] = 1
    persons = people[
        [
            "person_id",
            "person_weight",
            "age",
            "ssi_countable_resources",
            "ssi_baseline",
            "ssi_ten_twenty",
            "ssi_no_limit",
        ]
    ].copy()
    diagnostics = people.drop(
        columns=[
            *persons.columns.drop("person_id"),
            "has_social_security",
            "social_security_erased",
            "reported_social_security",
            "reports_ssi",
            "marital_unit_size",
        ]
    ).iloc[::-1]
    chunk = pd.DataFrame(
        {
            "person_id": people.person_id,
            "person_source_id": people.person_id.astype(float),
            "person_marital_unit_id": people.marital_unit_id,
            "SSI_VAL": people.reports_ssi * 100.0,
            "SS_VAL": people.reported_social_security.astype(float),
            **dict.fromkeys(SOCIAL_SECURITY_COLUMNS, 0.0),
        }
    )
    chunk["social_security_retirement"] = people.has_social_security * 100.0
    path = str(tmp_path / "chunk.h5")
    counts = {"person_count": len(people), "household_count": 5}
    manifest = {
        **counts,
        "chunk_paths": [path],
        "chunk_count": 1,
        "chunks": [{"path": path, **counts}],
        "nesting": {"person_count": len(people)},
    }
    return {
        "persons": persons,
        "diagnostics": diagnostics,
        "chunk": chunk,
        "manifest": manifest,
    }


def _write_run(directory, data):
    data["persons"].to_csv(directory / "persons.csv.gz", index=False)
    data["diagnostics"].to_csv(
        directory / "persons_diagnostics.csv.gz", index=False
    )
    households = pd.DataFrame({"household_id": range(5)})
    households.to_csv(directory / "households.csv.gz", index=False)
    with pd.HDFStore(directory / "chunk.h5", "w") as store:
        store.put("person", data["chunk"])
        store.put("household", households)
    manifest = data["manifest"]
    digest, _ = sha256_path(directory / "chunk.h5")
    manifest["chunks"][0]["sha256"] = digest
    provenance = {
        "analysis_year": 2026,
        "policyengine_version": "test",
        "bundle_id": "us-test",
        "dataset_sha256": "b" * 64,
    }
    common = {
        "variant": None,
        "variant_source_sha256": None,
        "code_digest": code_digest(),
        "bundle_manifest_sha256": "a" * 64,
    }
    outputs = {name: sha256_path(directory / name)[0] for name in TABLES}
    manifest.update(
        **common,
        source_sha256=provenance["dataset_sha256"],
        workers=[
            {
                **common,
                "scenario": scenario,
                "bundle_id": provenance["bundle_id"],
                "chunk": manifest["chunk_paths"][0],
                "chunk_sha256": digest,
                "output_sha256": outputs,
            }
            for scenario in SCENARIOS
        ],
    )
    (directory / "run_metadata.json").write_text(
        json.dumps({"provenance": provenance, "diagnostics": manifest})
    )
    write_receipt(directory)


def _run_checks(directory, data):
    _write_run(directory, data)
    return run_checks(directory, directory / "checks")


def test_admin_writes_tables_and_run_receipt_digest(tmp_path, run_inputs):
    tables = _run_checks(tmp_path, run_inputs)
    checks = tmp_path / "checks"
    digest, _ = sha256_path(tmp_path / "run_receipt.json")
    assert (checks / RECEIPT_DIGEST_FILE).read_text().strip() == digest
    for name, table in tables.items():
        assert (checks / f"{name}.csv").read_text() == table.to_csv(
            index=False
        )


def test_run_checks_aligns_complete_inputs_by_id(tmp_path, run_inputs):
    tables = _run_checks(tmp_path, run_inputs)
    erased = tables["new_recipients_with_erased_social_security"].set_index(
        ["scenario", "age_band"]
    )
    reporting = tables["new_recipients_by_reporting"].set_index(
        ["scenario", "age_band"]
    )
    assert erased.loc[("ten_twenty", "65 or older"), "share_pct"] == 10
    assert reporting.loc[("ten_twenty", "18-64"), "share_pct"] == 100


@pytest.mark.parametrize("source", ["persons", "diagnostics", "chunk"])
@pytest.mark.parametrize("problem", ["drop", "different", "duplicate", "null"])
def test_run_checks_requires_identical_person_ids(
    tmp_path, run_inputs, source, problem
):
    frame = run_inputs[source]
    if problem == "drop":
        run_inputs[source] = frame.drop(index=4)
    else:
        frame.loc[4, "person_id"] = {
            "different": 99,
            "duplicate": 3,
            "null": float("nan"),
        }[problem]
    with pytest.raises(ValueError, match="person_id|person_count"):
        _run_checks(tmp_path, run_inputs)


@pytest.mark.parametrize(
    "scope,key",
    [
        ("total", "person_count"),
        ("total", "household_count"),
        ("nesting", "person_count"),
        ("chunk", "person_count"),
        ("chunk", "household_count"),
    ],
)
def test_run_checks_validates_metadata_counts(
    tmp_path, run_inputs, scope, key
):
    manifest = run_inputs["manifest"]
    counts = {
        "total": manifest,
        "nesting": manifest["nesting"],
        "chunk": manifest["chunks"][0],
    }[scope]
    counts[key] -= 1
    with pytest.raises(ValueError, match=key):
        _run_checks(tmp_path, run_inputs)


@pytest.mark.parametrize(
    "column",
    ["SS_VAL", "SSI_VAL", "person_source_id", *SOCIAL_SECURITY_COLUMNS],
)
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_run_checks_rejects_unobserved_inputs(
    tmp_path, run_inputs, column, value
):
    # Person 2 is the only new working-age reporter. Person 4 has erased SS.
    row = 2 if column == "SSI_VAL" else 4
    run_inputs["chunk"].loc[row, column] = value
    with pytest.raises(ValueError, match=column):
        _run_checks(tmp_path, run_inputs)


@pytest.mark.parametrize(
    "source,column",
    [
        ("persons", "person_weight"),
        ("persons", "age"),
        ("persons", "ssi_ten_twenty"),
        ("diagnostics", "takes_up_ssi_if_eligible_baseline"),
    ],
)
def test_run_checks_rejects_missing_run_values(
    tmp_path, run_inputs, source, column
):
    run_inputs[source].loc[4, column] = float("nan")
    with pytest.raises(ValueError, match=column):
        _run_checks(tmp_path, run_inputs)


def test_admin_refuses_legacy_runs(tmp_path, run_inputs):
    _write_run(tmp_path, run_inputs)
    (tmp_path / "run_receipt.json").unlink()
    with pytest.raises(LegacyRun):
        run_checks(tmp_path, tmp_path / "checks")


def test_admin_refuses_substituted_persons(tmp_path, run_inputs):
    _run_checks(tmp_path, run_inputs)
    run_inputs["persons"].loc[4, "ssi_ten_twenty"] = 0
    run_inputs["persons"].to_csv(tmp_path / "persons.csv.gz", index=False)
    with pytest.raises(ValueError, match="differs from the run receipt"):
        run_checks(tmp_path, tmp_path / "checks")
    assert not (tmp_path / "checks" / RECEIPT_DIGEST_FILE).exists()


def test_compute_checks_uses_verified_table_bytes(tmp_path, run_inputs):
    _write_run(tmp_path, run_inputs)
    with open_run(tmp_path) as run:
        (tmp_path / "persons.csv.gz").unlink()
        (tmp_path / "persons_diagnostics.csv.gz").unlink()
        tables = compute_checks(run)
    assert "recipients_by_fine_age" in tables


@pytest.mark.parametrize(
    "source,column",
    [
        ("persons", "ssi_ten_twenty"),
        ("diagnostics", "takes_up_ssi_if_eligible_baseline"),
    ],
)
def test_admin_refuses_duplicate_measurement_headers(
    tmp_path, run_inputs, source, column
):
    frame = run_inputs[source]
    frame.insert(0, column, 0, allow_duplicates=True)
    with pytest.raises(ValueError, match="repeated columns"):
        _run_checks(tmp_path, run_inputs)


@pytest.mark.parametrize("table", ["persons", "persons_diagnostics"])
def test_admin_refuses_ragged_rows(tmp_path, run_inputs, table):
    _write_run(tmp_path, run_inputs)
    path = tmp_path / f"{table}.csv.gz"
    rows = gzip.decompress(path.read_bytes()).splitlines(keepends=True)
    rows[1] = b"extra," + rows[1]
    path.write_bytes(gzip.compress(b"".join(rows)))
    write_receipt(tmp_path)
    with pytest.raises(ValueError, match="row 2"):
        run_checks(tmp_path, tmp_path / "checks")


@pytest.mark.parametrize("column", ["age", "ssi_ten_twenty", "person_weight"])
def test_admin_checks_shared_columns_by_person(tmp_path, run_inputs, column):
    diagnostics = run_inputs["diagnostics"]
    diagnostics[column] = run_inputs["persons"][column]
    # Diagnostics deliberately have the reverse person order.
    _run_checks(tmp_path, run_inputs)
    diagnostics.loc[4, column] = 0
    with pytest.raises(ValueError, match=f"disagree on {column}"):
        _run_checks(tmp_path, run_inputs)


@pytest.mark.parametrize("value", [True, float("inf")])
def test_admin_refuses_invalid_shared_ids(tmp_path, run_inputs, value):
    for name in ("persons", "diagnostics"):
        run_inputs[name]["household_id"] = value
    with pytest.raises(ValueError, match="invalid household_id"):
        _run_checks(tmp_path, run_inputs)


@pytest.mark.parametrize(
    "source,column",
    [
        ("persons", "age"),
        ("persons", "person_weight"),
        ("persons", "ssi_baseline"),
        ("persons", "ssi_ten_twenty"),
        ("persons", "ssi_no_limit"),
        ("chunk", "SSI_VAL"),
        ("chunk", "SS_VAL"),
        *(("chunk", name) for name in SOCIAL_SECURITY_COLUMNS),
    ],
)
def test_admin_refuses_negative_observations(
    tmp_path, run_inputs, source, column
):
    run_inputs[source].loc[4, column] = -1
    with pytest.raises(ValueError, match=f"negative {column}"):
        _run_checks(tmp_path, run_inputs)


@pytest.mark.parametrize(
    "source,column",
    [
        ("persons", "age"),
        ("persons", "person_weight"),
        ("persons", "ssi_countable_resources"),
        ("persons", "ssi_baseline"),
        ("persons", "ssi_ten_twenty"),
        ("persons", "ssi_no_limit"),
        ("diagnostics", "marital_unit_id"),
        ("diagnostics", "is_ssi_eligible_no_limit"),
        ("diagnostics", "ssi_amount_if_eligible_no_limit"),
        ("diagnostics", "ssi_countable_income_no_limit"),
        ("diagnostics", "meets_ssi_resource_test_baseline"),
        ("diagnostics", "meets_ssi_resource_test_ten_twenty"),
        ("diagnostics", "meets_ssi_resource_test_no_limit"),
        ("diagnostics", "takes_up_ssi_if_eligible_baseline"),
        ("diagnostics", "is_ssi_aged_blind_disabled_baseline"),
        ("diagnostics", "meets_ssi_disability_criteria_baseline"),
        ("chunk", "person_marital_unit_id"),
    ],
)
def test_admin_refuses_nonfinite_measurements(
    tmp_path, run_inputs, source, column
):
    frame = run_inputs[source]
    frame[column] = frame[column].astype(float)
    frame.loc[4, column] = float("inf")
    with pytest.raises(ValueError, match=column):
        _run_checks(tmp_path, run_inputs)


@pytest.mark.parametrize(
    "marital", ["marital_unit_id", "person_marital_unit_id"]
)
@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_admin_accepts_equivalent_marital_ids(
    tmp_path, run_inputs, marital, dtype
):
    chunk = run_inputs["chunk"]
    chunk[marital] = chunk.pop("person_marital_unit_id").astype(dtype)
    tables = _run_checks(tmp_path, run_inputs)
    couples = tables["new_recipients_by_marital_status"].set_index(
        ["scenario", "age_band"]
    )
    assert couples.loc[("ten_twenty", "18-64"), "with_spouse"] == 30
    chunk.loc[2, marital] = 3
    with pytest.raises(ValueError, match="disagree on marital units"):
        _run_checks(tmp_path, run_inputs)
