import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from scripts import ss_restore_sensitivity as restore
from ssi_asset_limits import admin_checks, microcosm_run, run_receipt
from ssi_asset_limits.calculators import RESOURCE_BINS
from ssi_asset_limits.comparators import OACT_LETTERS
from ssi_asset_limits.microcosm_run import sha256_file
from ssi_asset_limits.publish import (
    HELD_OUT_TABLES,
    SCENARIOS,
    baseline_by_age,
    build_results,
    check_sensitivity,
    publish,
    scenario_by_age,
    scenario_resource_bins,
    scenario_summary,
)
from ssi_asset_limits.run_receipt import RESTORE, write_receipt

KEYS = ["baseline"] + [spec.key for spec in SCENARIOS]


def toy_frames():
    """Four people in three households, values chosen to hand-check."""

    persons = pd.DataFrame(
        {
            "person_id": [1, 2, 3, 4],
            "household_id": [10, 10, 20, 30],
            "person_weight": [100.0, 100.0, 50.0, 10.0],
            "age": [70, 68, 30, 10],
            "ssi_countable_resources": [5_000.0, 0.0, 15_000.0, 0.0],
            "ssi_baseline": [0.0, 0.0, 0.0, 6_000.0],
            "ssi_ten_twenty": [4_000.0, 0.0, 0.0, 6_000.0],
            "ssi_no_limit": [4_000.0, 0.0, 8_000.0, 6_000.0],
            "in_poverty_baseline": [True, True, True, False],
            "in_poverty_ten_twenty": [False, False, True, False],
            "in_poverty_no_limit": [False, False, False, False],
            "in_deep_poverty_baseline": [False, False, True, False],
            "in_deep_poverty_ten_twenty": [False, False, True, False],
            "in_deep_poverty_no_limit": [False, False, False, False],
        }
    )
    households = pd.DataFrame(
        {
            "household_id": [10, 20, 30],
            "household_weight": [100.0, 50.0, 10.0],
        }
    )
    for key in KEYS:
        bump = {"baseline": 0.0, "ten_twenty": 4_000.0, "no_limit": 4_000.0}
        households[f"household_net_income_{key}"] = [
            20_000.0 + bump[key],
            30_000.0 + (8_000.0 if key == "no_limit" else 0.0),
            9_000.0,
        ]
        households[f"snap_{key}"] = [
            1_000.0 - (500.0 if key != "baseline" else 0.0),
            0.0,
            0.0,
        ]
        households[f"income_tax_{key}"] = [0.0, 0.0, 0.0]
    return persons, households


def metric(rows, key):
    return next(row["value"] for row in rows if row["metric"] == key)


def test_summary_hand_checked():
    persons, households = toy_frames()
    rows = scenario_summary(persons, households, "ten_twenty")
    # Person 1 gains $4,000 at weight 100.
    assert metric(rows, "annual_ssi_cost") == pytest.approx(400_000)
    assert metric(rows, "new_recipients") == pytest.approx(100)
    assert metric(rows, "average_gain") == pytest.approx(4_000)
    # Persons 1 and 2 leave poverty (weight 100 each).
    assert metric(rows, "people_lifted_from_poverty") == pytest.approx(200)
    assert metric(rows, "baseline_recipients") == pytest.approx(10)
    assert metric(rows, "reform_recipients") == pytest.approx(110)
    assert metric(rows, "net_fiscal_cost") == pytest.approx(400_000)
    assert metric(rows, "snap_change") == pytest.approx(-50_000)


def test_poverty_rates_count_people_not_households():
    persons, households = toy_frames()
    rows = scenario_summary(persons, households, "ten_twenty")
    # Household 10 has two people who leave poverty; the population is 260
    # people in 160 weighted households.
    assert metric(rows, "poverty_rate_reduction") == pytest.approx(200 / 260)
    assert metric(rows, "deep_poverty_rate_reduction") == 0
    no_limit = scenario_summary(persons, households, "no_limit")
    assert metric(no_limit, "poverty_rate_reduction") == pytest.approx(
        250 / 260
    )
    assert metric(no_limit, "deep_poverty_rate_reduction") == pytest.approx(
        50 / 260
    )


@pytest.mark.parametrize("value", [0.5, "False"])
def test_publisher_refuses_poverty_flags_that_are_not_true_or_false(value):
    persons, households = toy_frames()
    persons["in_poverty_ten_twenty"] = persons["in_poverty_ten_twenty"].astype(
        object
    )
    persons.loc[0, "in_poverty_ten_twenty"] = value
    with pytest.raises(ValueError, match="in_poverty_ten_twenty"):
        scenario_summary(persons, households, "ten_twenty")


def test_by_age_hand_checked():
    persons, _ = toy_frames()
    rows = {r["age_group"]: r for r in scenario_by_age(persons, "no_limit")}
    assert rows["elderly_65_plus"]["new_recipients"] == pytest.approx(100)
    assert rows["adults_18_64"]["new_recipients"] == pytest.approx(50)
    assert rows["children_under_18"]["new_recipients"] == 0
    assert rows["adults_18_64"]["annual_ssi_cost"] == pytest.approx(400_000)
    assert rows["total_all_ages"]["cbpp_new_beneficiaries"] == 462_000
    ten = {r["age_group"]: r for r in scenario_by_age(persons, "ten_twenty")}
    assert ten["elderly_65_plus"]["cbpp_new_beneficiaries"] is None
    assert "not publish" in ten["elderly_65_plus"]["cbpp_note"]


def test_baseline_by_age_uses_ssa_federal_payment_counts():
    persons, _ = toy_frames()
    result = baseline_by_age(persons)
    by_group = {r["age_group"]: r for r in result["by_age"]}
    assert by_group["children_under_18"]["policyengine_recipients"] == 10
    assert by_group["elderly_65_plus"]["ssa_recipients"] == 2_382_142
    assert sum(r["ssa_recipients"] for r in result["by_age"]) == 7_289_843


def test_oact_letters_sum_to_their_totals_within_rounding():
    for letter in OACT_LETTERS:
        annual = sum(v for v in letter["annual"].values() if v is not None)
        # Annual figures are rounded to $0.1 billion; allow for that.
        assert annual == pytest.approx(letter["total_billions"], abs=0.15)


def test_publish_round_trip(tmp_path):
    persons, households = toy_frames()
    run = tmp_path / "run"
    write_run(run, persons, households)
    out = tmp_path / "out"
    results = publish(run, out)
    written = json.loads((out / "results.json").read_text())
    assert written == json.loads(json.dumps(results))
    assert set(written) == {
        "provenance",
        "population",
        "precision_note",
        "baseline",
        "scenarios",
        "comparators",
        "published_with",
        "held_out_checks",
    }
    assert set(written["provenance"]) == PROVENANCE.keys() - {"method_note"}
    assert (out / "ten_twenty_by_age.csv").exists()
    assert [s["key"] for s in written["scenarios"]] == [
        "ten_twenty",
        "no_limit",
    ]


@pytest.mark.parametrize("copies", [0, 2], ids=["gap", "overlap"])
def test_resource_bins_must_cover_each_person_once(
    tmp_path, monkeypatch, copies
):
    run, out = tmp_path / "run", tmp_path / "out"
    write_run(run, *toy_frames())
    # People in the first band have no SSI gain, so dollar totals still agree.
    bins = RESOURCE_BINS[:1] * copies + RESOURCE_BINS[1:]
    monkeypatch.setattr("ssi_asset_limits.publish.RESOURCE_BINS", bins)
    with pytest.raises(ValueError, match="resource bin"):
        publish(run, out)
    assert not out.exists()


def test_receipted_runner_summary(tmp_path):
    """Exercise the runner's two-person example with a finished run."""
    from tests.test_microcosm_run import provenance, run_frames

    persons, households, _ = run_frames()
    run = tmp_path / "run"
    write_run(run, persons, households, **provenance())
    published = publish(run, tmp_path / "out")
    assert published["provenance"] == {
        key: value
        for key, value in provenance().items()
        if key != "method_note"
    }
    assert published["baseline"]["total_recipients"] == 20
    assert published["baseline"]["total_federal_ssi"] == 120_000
    for scenario in published["scenarios"]:
        assert metric(scenario["summary"], "new_recipients") == 20
        assert metric(scenario["summary"], "annual_ssi_cost") == 80_000


@st.composite
def populations(draw):
    """People grouped into households of one or more, sharing its weight."""

    n = draw(st.integers(min_value=1, max_value=40))
    floats = st.floats(min_value=0, max_value=20_000, allow_nan=False)
    membership = draw(st.lists(st.integers(0, n - 1), min_size=n, max_size=n))
    household_of = pd.factorize(pd.Series(membership))[0]
    count = int(household_of.max()) + 1
    household_weight = np.array(
        draw(
            st.lists(
                st.floats(min_value=0.1, max_value=1e4),
                min_size=count,
                max_size=count,
            )
        )
    )
    persons = pd.DataFrame(
        {
            "person_id": np.arange(n),
            "household_id": household_of,
            "person_weight": household_weight[household_of],
            "age": draw(st.lists(st.integers(0, 90), min_size=n, max_size=n)),
            "ssi_countable_resources": draw(
                st.lists(floats, min_size=n, max_size=n)
            ),
        }
    )
    for key in KEYS:
        persons[f"ssi_{key}"] = draw(st.lists(floats, min_size=n, max_size=n))
        persons[f"in_poverty_{key}"] = draw(
            st.lists(st.booleans(), min_size=n, max_size=n)
        )
        persons[f"in_deep_poverty_{key}"] = persons[
            f"in_poverty_{key}"
        ] & np.array(draw(st.lists(st.booleans(), min_size=n, max_size=n)))
    households = pd.DataFrame(
        {
            "household_id": np.arange(count),
            "household_weight": household_weight,
        }
    )
    for key in KEYS:
        households[f"household_net_income_{key}"] = (
            persons.groupby("household_id")[f"ssi_{key}"]
            .sum()
            .reindex(households["household_id"])
            .to_numpy()
        )
        households[f"snap_{key}"] = 0.0
        households[f"income_tax_{key}"] = 0.0
    return persons, households


@settings(max_examples=150, deadline=None)
@given(populations())
def test_accounting_identities(frames):
    persons, households = frames
    for spec in SCENARIOS:
        summary = scenario_summary(persons, households, spec.key)
        by_age = {
            r["age_group"]: r for r in scenario_by_age(persons, spec.key)
        }
        groups = ["children_under_18", "adults_18_64", "elderly_65_plus"]
        total = metric(summary, "annual_ssi_cost")
        # Age groups partition people: their parts add to the totals.
        assert sum(
            by_age[g]["annual_ssi_cost"] for g in groups
        ) == pytest.approx(total, rel=1e-9, abs=1e-6)
        assert sum(
            by_age[g]["new_recipients"] for g in groups
        ) == pytest.approx(
            metric(summary, "new_recipients"), rel=1e-9, abs=1e-9
        )
        # Resource bins partition people with non-negative resources.
        bins = scenario_resource_bins(persons, spec.key)
        assert sum(b["ssi_increase"] for b in bins) == pytest.approx(
            total, rel=1e-9, abs=1e-6
        )
        assert sum(b["people"] for b in bins) == pytest.approx(
            persons["person_weight"].sum(), rel=1e-9
        )
        # Recipients after = before + new - those who stop receiving.
        w = persons["person_weight"]
        lost = (persons["ssi_baseline"] > 0) & (
            persons[f"ssi_{spec.key}"] <= 0
        )
        assert metric(summary, "reform_recipients") == pytest.approx(
            metric(summary, "baseline_recipients")
            + metric(summary, "new_recipients")
            - float(w[lost].sum()),
            rel=1e-9,
            abs=1e-6,
        )
        # Household net income here equals SSI, so the two changes agree.
        assert metric(summary, "net_fiscal_cost") == pytest.approx(
            total, rel=1e-9, abs=1e-6
        )
        # Poverty rates are shares of people, not of households.
        for flag, name in (
            ("in_poverty", "poverty_rate_reduction"),
            ("in_deep_poverty", "deep_poverty_rate_reduction"),
        ):
            before = float(w[persons[f"{flag}_baseline"]].sum())
            after = float(w[persons[f"{flag}_{spec.key}"]].sum())
            assert metric(summary, name) == pytest.approx(
                (before - after) / float(w.sum()), rel=1e-9, abs=1e-12
            )


@settings(max_examples=60, deadline=None)
@given(populations(), st.floats(min_value=0.5, max_value=20))
def test_weight_scaling(frames, factor):
    persons, households = frames
    scaled_p = persons.assign(person_weight=persons["person_weight"] * factor)
    scaled_h = households.assign(
        household_weight=households["household_weight"] * factor
    )
    for spec in SCENARIOS:
        a = scenario_summary(persons, households, spec.key)
        b = scenario_summary(scaled_p, scaled_h, spec.key)
        for row_a, row_b in zip(a, b):
            if row_a["metric"] in {
                "average_gain",
                "poverty_rate_reduction",
                "deep_poverty_rate_reduction",
            }:
                assert row_b["value"] == pytest.approx(
                    row_a["value"], rel=1e-9, abs=1e-9
                )
            else:
                assert row_b["value"] == pytest.approx(
                    row_a["value"] * factor, rel=1e-9, abs=1e-6
                )


def test_no_change_reform_publishes_zero_deltas():
    persons, households = toy_frames()
    for key in ("ten_twenty", "no_limit"):
        persons[f"ssi_{key}"] = persons["ssi_baseline"]
        households[f"household_net_income_{key}"] = households[
            "household_net_income_baseline"
        ]
        households[f"snap_{key}"] = households["snap_baseline"]
        persons[f"in_poverty_{key}"] = persons["in_poverty_baseline"]
        persons[f"in_deep_poverty_{key}"] = persons["in_deep_poverty_baseline"]
    results = build_results(persons, households, {"provenance": {}})
    for scenario in results["scenarios"]:
        for row in scenario["summary"]:
            if row["metric"] not in {
                "baseline_recipients",
                "reform_recipients",
            }:
                assert row["value"] == 0


def test_sensitivity_runs_cannot_be_published_as_the_estimate(tmp_path):
    persons, households = toy_frames()
    run = tmp_path / "run"
    write_run(run, persons, households, "resource_deeming")
    with pytest.raises(ValueError, match="sensitivity run"):
        publish(run, tmp_path / "out")
    results = publish(run, tmp_path / "variant-out", allow_variant=True)
    assert [s["key"] for s in results["scenarios"]] == [
        "ten_twenty",
        "no_limit",
    ]


@pytest.mark.parametrize(
    ("cwd", "target"),
    [
        ("project", "public/data"),
        ("project/scripts", "../public/data"),
        (".", "absolute"),
        ("checkout", "public/data"),
    ],
)
def test_sensitivity_cannot_overwrite_public_data(
    tmp_path, monkeypatch, cwd, target
):
    project = tmp_path / "project"
    module = project / "src/ssi_asset_limits/publish.py"
    monkeypatch.setattr("ssi_asset_limits.publish.__file__", str(module))
    run = tmp_path / "run"
    write_run(run, *toy_frames(), "resource_deeming")
    (tmp_path / cwd).mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(tmp_path / cwd)
    out = project / "public/data" if target == "absolute" else Path(target)
    with pytest.raises(ValueError, match="sensitivity run"):
        publish(run, out, allow_variant=True)
    assert not out.exists()


@pytest.mark.parametrize("variant", [RESTORE, "resource_deeming"])
def test_standalone_sensitivity_provenance(tmp_path, variant):
    run, out = tmp_path / "run", tmp_path / "out"
    metadata = write_run(run, *toy_frames(), variant)
    publish(run, out, allow_variant=True)
    provenance = json.loads((out / "results.json").read_text())["provenance"]
    assert provenance["variant"] == variant
    assert (
        provenance.get("variant_source_sha256")
        == metadata["diagnostics"]["variant_source_sha256"]
    )


def test_held_out_checks_are_recomputed_from_verified_run(tmp_path):
    persons, households = toy_frames()
    run = tmp_path / "run"
    write_run(run, persons, households, erased=True)
    other = tmp_path / "other"
    write_run(other, persons, households)
    copied = admin_checks.run_checks(other, run / "checks")
    name = "new_recipients_with_erased_social_security"
    assert copied[name].with_erased_social_security.sum() == 0

    tables = publish(run, tmp_path / "out")["held_out_checks"]
    assert tables.keys() == HELD_OUT_TABLES.keys()
    for key, columns in HELD_OUT_TABLES.items():
        assert list(tables[key][0]) == columns
    (older,) = [
        row
        for row in tables[name]
        if row["age_band"] == "65 or older" and row["scenario"] == "ten_twenty"
    ]
    assert older["with_erased_social_security"] == 100
    assert older["share_pct"] == 100


@pytest.mark.parametrize(
    "file", ["persons.csv.gz", "households.csv.gz", "chunk.h5"]
)
def test_publisher_refuses_changed_run_files(tmp_path, file):
    persons, households = toy_frames()
    run = tmp_path / "run"
    write_run(run, persons, households)
    if file == "households.csv.gz":
        households["household_net_income_ten_twenty"] = households[
            "household_net_income_no_limit"
        ]
        households.to_csv(run / file, index=False)
    elif file == "persons.csv.gz":
        persons.assign(age=persons.age + 1).to_csv(run / file, index=False)
    else:
        (run / file).write_bytes(b"other chunk")
    with pytest.raises(ValueError, match="differs from the run receipt"):
        publish(run, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("legacy", ["main", "sensitivity"])
def test_publisher_refuses_legacy_runs(tmp_path, legacy):
    persons, households = toy_frames()
    run, other = tmp_path / "main", tmp_path / "sensitivity"
    write_run(run, persons, households)
    write_run(other, persons, households, "resource_deeming")
    (tmp_path / legacy / "run_receipt.json").unlink()
    with pytest.raises(run_receipt.LegacyRun):
        publish(run, tmp_path / "out", sensitivity_dirs=[other])
    assert not (tmp_path / "out").exists()


PROVENANCE = {
    "analysis_year": 2026,
    "bundle_id": "us-6.2.5",
    "policyengine_version": "6.2.5",
    "dataset_sha256": "b" * 64,
    "dataset_build_id": "build",
    "model_version": "2.2.1",
    "code_commit": "c0ffee",
    "generated_at": "2026-10-10T00:00:00+00:00",
    "method_note": "The run's own note.",
}


def write_run(
    path, persons, households, variant=None, *, erased=False, **overrides
):
    """One complete chunk, including the observations for held-out checks."""
    path.mkdir()
    persons.to_csv(path / "persons.csv.gz", index=False)
    households.to_csv(path / "households.csv.gz", index=False)
    observations = persons[["person_id", "household_id"]].copy()
    for scenario in KEYS:
        for flag in microcosm_run.DIAGNOSTIC_FLAGS:
            observations[f"{flag}_{scenario}"] = 1
    observations["ssi_amount_if_eligible_no_limit"] = 8000
    observations["ssi_countable_income_no_limit"] = 0
    observations.to_csv(path / "persons_diagnostics.csv.gz", index=False)
    chunk = path / "chunk.h5"
    with pd.HDFStore(chunk, "w") as store:
        store.put(
            "person",
            pd.DataFrame(
                {
                    "person_id": persons.person_id,
                    "person_marital_unit_id": persons.household_id,
                    "person_source_id": persons.person_id,
                    "SS_VAL": [100 if erased else 0]
                    + [0] * (len(persons) - 1),
                    "SSI_VAL": 0,
                    **dict.fromkeys(admin_checks.SOCIAL_SECURITY_COLUMNS, 0),
                }
            ),
        )
        store.put("household", households[["household_id"]])
    provenance = {**PROVENANCE, **overrides}
    counts = {"person_count": len(persons), "household_count": len(households)}
    reform = variant if variant != RESTORE else None
    source = microcosm_run.variant_source_sha256(reform)
    code = run_receipt.code_digest()
    diagnostics = {
        **counts,
        "variant": variant,
        "source_sha256": provenance["dataset_sha256"],
        "variant_source_sha256": source,
        "bundle_manifest_sha256": "a" * 64,
        "code_digest": code,
        "workers": [
            {
                "scenario": scenario,
                "bundle_id": provenance["bundle_id"],
                "bundle_manifest_sha256": "a" * 64,
                "code_commit": provenance["code_commit"],
                "code_digest": code,
                "variant": reform,
                "variant_source_sha256": source,
                "chunk": str(chunk),
                "chunk_sha256": sha256_file(chunk),
                "output_sha256": {
                    name: sha256_file(path / name)
                    for name in run_receipt.TABLES
                },
            }
            for scenario in KEYS
        ],
    }
    if variant == RESTORE:
        diagnostics["certified_chunk_paths"] = [str(chunk)]
        # Every household counts as rerun unless a test says otherwise.
        (path / "chunks").mkdir()
        repaired = path / "chunks" / "repaired.h5"
        households[["household_id"]].to_hdf(repaired, key="household")
        set_candidate(diagnostics, repaired, 3_566)
    else:
        diagnostics.update(
            chunk_count=1,
            chunk_paths=[str(chunk)],
            chunks=[
                {"path": str(chunk), "sha256": sha256_file(chunk), **counts}
            ],
        )
    metadata = {"provenance": provenance, "diagnostics": diagnostics}
    write_metadata(path, metadata)
    return metadata


def write_metadata(path, metadata):
    (path / "run_metadata.json").write_text(json.dumps(metadata))
    write_receipt(path)


def set_candidate(diagnostics, path, households):
    digest = sha256_file(path)
    diagnostics["repaired_chunk"] = str(path)
    diagnostics["candidate"] = {
        "code_digest": diagnostics["code_digest"],
        "script_sha256": sha256_file(Path(restore.__file__)),
        "households": households,
        "sha256": digest,
        "source_sha256": PROVENANCE["dataset_sha256"],
        "bundle_manifest_sha256": diagnostics["bundle_manifest_sha256"],
    }
    for worker in diagnostics["workers"]:
        worker["chunk"] = str(path)
        worker["chunk_sha256"] = digest


@pytest.mark.parametrize("run", ["certified", "restored"])
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("bundle_id", "us-6.27.1"),
        ("bundle_id", None),
        ("bundle_manifest_sha256", "b" * 64),
    ],
)
def test_publisher_refuses_mixed_worker_bundles(tmp_path, run, field, value):
    persons, households = toy_frames()
    certified = write_run(tmp_path / "run", persons, households)
    restored = write_run(
        tmp_path / "restored",
        persons,
        households,
        "restore_cps_social_security",
    )
    # All three workers ran the same code on the same candidate.
    metadata = certified if run == "certified" else restored
    metadata["diagnostics"]["workers"][1][field] = value
    with pytest.raises(ValueError, match="bundle"):
        check_sensitivity(
            persons, restored, persons, certified, tmp_path / "restored"
        )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("file", "SHA-256"),
        ("candidate", "SHA-256"),
        ("source_sha256", "source"),
        ("bundle_manifest_sha256", "bundle"),
        ("worker", "SHA-256"),
        ("duplicate", "scenario"),
        ("missing", "scenario"),
    ],
)
def test_publisher_requires_workers_for_the_same_candidate(
    tmp_path, change, message
):
    persons, households = toy_frames()
    certified = write_run(tmp_path / "run", persons, households)
    path = tmp_path / "restored"
    restored = write_run(
        path, persons, households, "restore_cps_social_security"
    )
    diagnostics = restored["diagnostics"]
    workers = diagnostics["workers"]
    if change == "file":
        (path / "chunks" / "repaired.h5").write_bytes(b"changed")
    elif change == "candidate":
        del diagnostics["candidate"]["sha256"]
    elif change in ("source_sha256", "bundle_manifest_sha256"):
        diagnostics["candidate"][change] = "d" * 64
    elif change == "worker":
        workers[1]["chunk_sha256"] = "0" * 64
    elif change == "duplicate":
        workers[1]["scenario"] = workers[0]["scenario"]
    else:
        workers.pop()
    with pytest.raises(ValueError, match=message):
        check_sensitivity(persons, restored, persons, certified, path)


def test_sensitivity_runs_are_summarised_beside_the_estimate(tmp_path):
    persons, households = toy_frames()
    write_run(tmp_path / "run", persons, households)
    restored = persons.assign(ssi_ten_twenty=persons["ssi_baseline"])
    write_run(
        tmp_path / "restored",
        restored,
        households,
        "restore_cps_social_security",
        code_commit="beef",
    )
    results = publish(
        tmp_path / "run",
        tmp_path / "out",
        sensitivity_dirs=[tmp_path / "restored"],
    )
    (sens,) = results["sensitivities"]
    assert sens["key"] == "restore_cps_social_security"
    by_age = {
        row["age_group"]: row
        for row in next(
            s for s in sens["scenarios"] if s["key"] == "no_limit"
        )["by_age"]
    }
    # Persons 1 (70) and 3 (30) are new under removal.
    assert by_age["elderly_65_plus"]["new_recipient_records"] == 1
    assert by_age["total_all_ages"]["new_recipient_records"] == 2
    assert "3,566 households" in sens["description"]
    assert sens["provenance"]["code_commit"] == "beef"
    assert sens["provenance"]["variant_source_sha256"] is None
    assert sens["provenance"]["run_receipt_sha256"] == sha256_file(
        tmp_path / "restored" / "run_receipt.json"
    )
    ten = next(s for s in sens["scenarios"] if s["key"] == "ten_twenty")
    total = next(
        r for r in ten["by_age"] if r["age_group"] == "total_all_ages"
    )
    assert total["new_recipients"] == 0
    main_total = next(
        r
        for r in results["scenarios"][0]["by_age"]
        if r["age_group"] == "total_all_ages"
    )
    assert main_total["new_recipients"] == pytest.approx(100)
    # The run's own method note stays in run_metadata.json.
    assert "method_note" not in results["provenance"]
    assert results["population"] == {
        "households": 3,
        "persons": 4,
        # Weights 100, 50, 10: the two largest hold 93.75 percent.
        "households_with_99pct_of_weight": 3,
    }


@pytest.mark.parametrize("variant", [RESTORE, "resource_deeming"])
def test_publisher_verifies_assembled_sensitivity(tmp_path, variant):
    persons, households = toy_frames()
    run, other = tmp_path / "run", tmp_path / "other"
    write_run(run, persons, households)
    write_run(other, persons, households, variant)
    persons.assign(ssi_ten_twenty=persons.ssi_baseline).to_csv(
        other / "persons.csv.gz", index=False
    )
    with pytest.raises(ValueError, match=r"persons.csv.gz differs"):
        publish(run, tmp_path / "out", sensitivity_dirs=[other])
    assert not (tmp_path / "out").exists()


def test_restoration_cannot_be_published_as_deeming(tmp_path):
    persons, households = toy_frames()
    run, other = tmp_path / "run", tmp_path / "other"
    certified = write_run(run, persons, households)
    metadata = write_run(other, persons, households, RESTORE)
    metadata["diagnostics"]["variant"] = "resource_deeming"
    (other / "run_metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="run_metadata.json differs"):
        publish(run, tmp_path / "out", sensitivity_dirs=[other])
    # A label mix-up during production cannot even get a matching receipt.
    with pytest.raises(ValueError, match="splice fields"):
        write_receipt(other)
    with pytest.raises(ValueError, match="splice fields"):
        check_sensitivity(persons, metadata, persons, certified, other)


@pytest.mark.parametrize("variant", [RESTORE, "resource_deeming"])
@pytest.mark.parametrize(
    "field", ["code_digest", "variant_source_sha256", "variant"]
)
def test_publisher_rejects_mixed_sensitivity_workers(tmp_path, variant, field):
    persons, households = toy_frames()
    run, other = tmp_path / "run", tmp_path / "other"
    write_run(run, persons, households)
    metadata = write_run(other, persons, households, variant)
    worker = metadata["diagnostics"]["workers"][1]
    if field == "variant":
        worker[field] = None if worker[field] else "resource_deeming"
    else:
        worker[field] = "f" * 64
    write_metadata(other, metadata)
    with pytest.raises(ValueError, match=field):
        publish(run, tmp_path / "out", sensitivity_dirs=[other])
    assert not (tmp_path / "out").exists()


def test_publisher_uses_sensitivity_receipt_label(tmp_path):
    persons, households = toy_frames()
    run, other = tmp_path / "run", tmp_path / "other"
    write_run(run, persons, households)
    write_run(other, persons, households, "resource_deeming")
    results = publish(run, tmp_path / "out", sensitivity_dirs=[other])
    (sensitivity,) = results["sensitivities"]
    assert sensitivity["key"] == "resource_deeming"
    assert sensitivity["provenance"]["variant_source_sha256"] == (
        microcosm_run.variant_source_sha256("resource_deeming")
    )
    with pytest.raises(ValueError, match="not a sensitivity run"):
        publish(run, tmp_path / "bad", sensitivity_dirs=[run])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"dataset_sha256": "other"}, "dataset_sha256"),
        ({"model_version": "2.38.1"}, "model_version"),
        (
            {"bundle_id": "us-6.27.1", "policyengine_version": "6.27.1"},
            "different certified bundle",
        ),
        ("people", "different people"),
        ("weights", "different person weights"),
        ("swapped", "different person weights"),
    ],
)
def test_sensitivity_runs_must_share_the_published_population(
    tmp_path, change, message
):
    persons, households = toy_frames()
    write_run(tmp_path / "run", persons, households)
    other = persons
    overrides = {}
    if change == "people":
        other = persons.assign(person_id=persons["person_id"] + 100)
    elif change == "weights":
        other = persons.assign(person_weight=persons["person_weight"] * 1.01)
    elif change == "swapped":
        # Same total, but two people trade weights.
        swapped = persons["person_weight"].to_numpy().copy()
        swapped[[2, 3]] = swapped[[3, 2]]
        other = persons.assign(person_weight=swapped)
    else:
        overrides = change
    write_run(
        tmp_path / "variant",
        other,
        households,
        "resource_deeming",
        **overrides,
    )
    with pytest.raises(ValueError, match=message):
        publish(
            tmp_path / "run",
            tmp_path / "out",
            sensitivity_dirs=[tmp_path / "variant"],
        )


def test_a_spliced_rerun_may_change_only_the_households_it_reran(tmp_path):
    persons, households = toy_frames()
    write_run(tmp_path / "run", persons, households)
    # The restore rerun reran one household (candidate count 3,566 in the
    # helper); shrink that to 1 and change two households.
    changed = persons.assign(
        ssi_no_limit=persons["ssi_no_limit"] + [1.0, 0.0, 1.0, 0.0]
    )
    write_run(
        tmp_path / "restored",
        changed,
        households,
        "restore_cps_social_security",
    )
    metadata_path = tmp_path / "restored" / "run_metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["diagnostics"]["candidate"]["households"] = 1
    write_metadata(metadata_path.parent, metadata)
    with pytest.raises(ValueError, match="changes 2 households"):
        publish(
            tmp_path / "run",
            tmp_path / "out",
            sensitivity_dirs=[tmp_path / "restored"],
        )
    metadata["diagnostics"]["candidate"]["households"] = 2
    write_metadata(metadata_path.parent, metadata)
    publish(
        tmp_path / "run",
        tmp_path / "out2",
        sensitivity_dirs=[tmp_path / "restored"],
    )


def test_a_spliced_rerun_may_not_change_flags_or_other_households(tmp_path):
    persons, households = toy_frames()
    write_run(tmp_path / "run", persons, households)
    # Only household 30 (person 4) was rerun.
    repaired = tmp_path / "repaired.h5"
    with pd.HDFStore(repaired, "w") as store:
        store.put("/household", pd.DataFrame({"household_id": [30]}))

    def rerun(name, frame):
        write_run(
            tmp_path / name, frame, households, "restore_cps_social_security"
        )
        path = tmp_path / name / "run_metadata.json"
        metadata = json.loads(path.read_text())
        set_candidate(metadata["diagnostics"], repaired, 1)
        (tmp_path / name / "chunks" / "repaired.h5").unlink()
        write_metadata(path.parent, metadata)
        return tmp_path / name

    inside = persons.assign(
        ssi_no_limit=persons["ssi_no_limit"] + [0, 0, 0, 1]
    )
    publish(
        tmp_path / "run",
        tmp_path / "ok",
        sensitivity_dirs=[rerun("a", inside)],
    )
    # A flag flipped in household 10, which was not rerun.
    flipped = persons.copy()
    flipped.loc[0, "in_poverty_no_limit"] = True
    with pytest.raises(ValueError, match="did not rerun"):
        publish(
            tmp_path / "run",
            tmp_path / "bad",
            sensitivity_dirs=[rerun("b", flipped)],
        )


def test_results_record_the_code_that_published_them(tmp_path):
    persons, households = toy_frames()
    write_run(tmp_path / "run", persons, households)
    results = publish(tmp_path / "run", tmp_path / "out")
    state = results["published_with"]["publisher"]
    assert set(state) == {"code_commit", "code_dirty"}
    assert results["published_with"]["run_receipt_sha256"] == sha256_file(
        tmp_path / "run" / "run_receipt.json"
    )


def test_published_deeming_run_used_the_reform_in_the_repository():
    """The page's deeming sensitivity must come from the vendored reform."""
    from ssi_asset_limits.microcosm_run import variant_source_sha256

    root = Path(__file__).resolve().parents[1]
    results = json.loads((root / "public/data/results.json").read_text())
    (deeming,) = [
        s
        for s in results.get("sensitivities", [])
        if s["key"] == "resource_deeming"
    ]
    assert deeming["provenance"]["variant_source_sha256"] == (
        variant_source_sha256("resource_deeming")
    )


def test_a_spliced_rerun_without_its_repaired_chunk_is_refused(tmp_path):
    persons, households = toy_frames()
    write_run(tmp_path / "run", persons, households)
    write_run(
        tmp_path / "restored",
        persons,
        households,
        "restore_cps_social_security",
    )
    (tmp_path / "restored" / "chunks" / "repaired.h5").unlink()
    with pytest.raises(ValueError, match=r"repaired\.h5 is missing"):
        publish(
            tmp_path / "run",
            tmp_path / "out",
            sensitivity_dirs=[tmp_path / "restored"],
        )
