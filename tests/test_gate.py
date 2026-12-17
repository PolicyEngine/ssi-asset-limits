import json
import shutil
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from ssi_asset_limits import admin_checks, gate, microcosm_run, run_receipt

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results/admin-checks"
HOLDOUTS = ROOT / "tests/fixtures/release-3b3de63"


@given(
    st.lists(
        st.sampled_from(["pass", "fail", "unknown"]), min_size=6, max_size=6
    ),
    st.sampled_from(tuple(gate.ITEMS)),
)
def test_gate_requires_all_six_passes(statuses, key):
    items = {
        name: {"status": status}
        for name, status in zip(gate.ITEMS, statuses, strict=True)
    }
    assert gate.gate_passes(items) == (set(statuses) == {"pass"})
    items[key]["status"] = "unknown"
    assert not gate.gate_passes(items)
    del items[key]
    assert not gate.gate_passes(items)


# (benchmark, limit, relative, inclusive) for G1 (both bands), G2-G5.
RULES = [
    *((target, 5, True, True) for target in gate.COUNTS.values()),
    (0, 2, False, False),
    (57.13, 10, False, True),
    (56.1, 5, False, True),
    (0, 5, False, False),
]


@given(
    st.sampled_from(RULES),
    st.sampled_from([-1, 1]),
    st.integers(1, 100000),
)
def test_bounds_at_and_beside_the_edge(rule, side, millionths):
    benchmark, limit, relative, inclusive = rule
    target = Decimal(str(benchmark))
    radius = target * limit / 100 if relative else Decimal(limit)
    direction = side if target else 1
    edge = target + direction * radius
    step = direction * Decimal(millionths) / 1_000_000
    kwargs = {"relative": relative, "inclusive": inclusive}
    at_edge = gate._status(edge, benchmark, limit, **kwargs)
    assert at_edge == ("pass" if inclusive else "fail")
    assert gate._status(edge + step, benchmark, limit, **kwargs) == "fail"
    assert gate._status(edge - step, benchmark, limit, **kwargs) == "pass"


@pytest.mark.parametrize(
    "inputs,key,limit",
    [
        (
            {
                "affected": True,
                "weights": [
                    3905779,
                    1300000,
                    1082142,
                    10.00000000000013,
                    490.00000000000637,
                    10,
                    90,
                ],
            },
            "G2",
            2,
        ),
        (
            {
                "reporter": True,
                "weights": [
                    3905779,
                    1300000,
                    1082142,
                    10,
                    90,
                    10.00000000000006,
                    190.00000000000114,
                ],
            },
            "G5",
            5,
        ),
    ],
    indirect=["inputs"],
)
def test_fewer_than_means_the_limit_itself_fails(inputs, tmp_path, key, limit):
    # The default CSV parser moves these exact decimal ratios below the edge.
    assert gate_cli(inputs, tmp_path) == 1
    report = json.loads((tmp_path / "gate.json").read_text())
    assert report["items"][key]["measured"] == limit
    assert report["items"][key]["status"] == "fail"
    assert all(
        item["status"] == "pass"
        for name, item in report["items"].items()
        if name != key
    )
    assert f"<{limit}%" in gate.markdown(report)


@pytest.mark.parametrize(
    "inputs,counts,overlap",
    [
        (
            {
                "split": True,
                "weights": [
                    3710490.0498,
                    1066568.34817,
                    1196466.55163,
                    10,
                    90,
                    10,
                    90,
                ],
            },
            {"18-64": 3710490.05, "65+": 2263034.90},
            47.13,
        ),
        (
            {
                "weights": [
                    4101067.95,
                    1679088.52083,
                    822160.57917,
                    10,
                    90,
                    10,
                    90,
                ]
            },
            {"18-64": 4101067.95, "65+": 2501249.10},
            67.13,
        ),
    ],
    indirect=["inputs"],
)
def test_assembled_inclusive_edges_pass(inputs, tmp_path, counts, overlap):
    assert gate_cli(inputs, tmp_path) == 0
    report = json.loads((tmp_path / "gate.json").read_text())
    assert report["passed"] is True
    assert report["items"]["G1"]["measured"] == counts
    assert report["items"]["G3"]["measured"] == overlap


@given(
    st.sampled_from(RULES),
    st.integers(-2000, 2000),
    st.integers(0, 1000),
)
def test_moving_toward_benchmark_cannot_lose_a_pass(rule, offset, fraction):
    benchmark, limit, relative, inclusive = rule
    kwargs = {"relative": relative, "inclusive": inclusive}
    target = Decimal(str(benchmark))
    radius = target * limit / 100 if relative else Decimal(limit)
    delta = radius * (offset if target else abs(offset)) / 1000
    far = target + delta
    near = target + delta * fraction / 1000
    if gate._status(far, benchmark, limit, **kwargs) == "pass":
        assert gate._status(near, benchmark, limit, **kwargs) == "pass"


def write_frame(path, storage="table", foreign_key="person_household_id"):
    people = pd.DataFrame(
        {
            foreign_key: [21, 21, 12, 12, 13, 45],
            "age": [65, 72, 80, 66, 95, 64],
            "A_MARITL": [1, 2, 3, 4, 7, 1],
            "person_weight": [9, 1, 1, 1, 1, 1],
        }
    )
    households = pd.DataFrame(
        {
            "household_id": [12, 13, 21, 45],
            "household_weight": [16.0, 28.0, 20.0, 1000.0],
        }
    )
    with pd.HDFStore(path, "w") as store:
        store.put("person", people, format=storage)
        store.put("household", households, format=storage)
    return path


@pytest.mark.parametrize("storage", ["fixed", "table"])
@pytest.mark.parametrize("key", ["person_household_id", "household_id"])
def test_g4_maps_households_and_counts_all_three_codes(tmp_path, storage, key):
    path = write_frame(tmp_path / "frame.h5", storage, key)
    # (20 + 20 + 16) / (20 + 20 + 16 + 16 + 28)
    assert gate.married_share_pct(path) == pytest.approx(56)


def test_g4_unknown_if_weight_cannot_be_mapped(tmp_path):
    path = write_frame(tmp_path / "frame.h5")
    with pd.HDFStore(path, "a") as store:
        store.put("household", store["household"].iloc[1:])
    assert gate.married_share_pct(path) is None


@pytest.mark.parametrize(
    "inputs,status",
    [
        # A tiny additional unmarried weight puts the share below 51.1%.
        # Widening the float32s before taking decimal text flips the verdict.
        (
            {
                "older_weights": [
                    511 * 16425 / 16384,
                    489 * 16425 / 16384,
                    1e-14,
                    0,
                ]
            },
            "fail",
        ),
        ({"older_weights": [0.511, 0.489, 0, 0]}, "pass"),
        ({"older_weights": [0.611, 0.389, 0, 0]}, "pass"),
    ],
    indirect=["inputs"],
)
def test_g4_uses_stored_weight_precision_at_limits(inputs, tmp_path, status):
    exit_code = gate_cli(inputs, tmp_path)
    report = json.loads((tmp_path / "gate.json").read_text())
    assert report["items"]["G4"]["status"] == status
    assert exit_code == int(status == "fail")


def make_run(
    run,
    frame,
    *,
    affected=False,
    reporter=False,
    weights=None,
    older_weights=None,
    omitted=None,
    split=False,
):
    """Complete assembled tables, a partition and three worker receipts."""
    run.mkdir()
    ids = range(7)
    if weights is None:
        weights = [3905779, 1300000, 1082142, 10, 90, 10, 90]
    people = pd.DataFrame(
        {
            "person_id": ids,
            "household_id": ids,
            "person_weight": weights,
            "age": [35, 71, 75, 68, 78, 50, 39],
            "ssi_countable_resources": [0, 0, 0, 2500, 2500, 2500, 2500],
            "ssi_baseline": [100, 100, 100, 0, 0, 0, 0],
            "ssi_ten_twenty": 100,
            "ssi_no_limit": 100,
        }
    )
    households = pd.DataFrame(
        {
            "household_id": ids,
            "household_weight": [500, 56, 20, 14, 10, 100, 100],
        }
    )
    if older_weights is not None:
        households["household_weight"] = pd.Series(
            [500, *older_weights, 100, 100], dtype="float32"
        )
    diagnostics = pd.DataFrame(
        {
            "person_id": ids,
            "household_id": ids,
            "marital_unit_id": ids,
            "is_ssi_eligible_no_limit": 1,
            "ssi_amount_if_eligible_no_limit": 500,
            "ssi_countable_income_no_limit": 400,
            "meets_ssi_resource_test_baseline": [1, 1, 1, 0, 0, 0, 0],
            "meets_ssi_resource_test_ten_twenty": 1,
            "meets_ssi_resource_test_no_limit": 1,
            "is_ssi_aged_blind_disabled_baseline": 1,
            "meets_ssi_disability_criteria_baseline": 1,
            "takes_up_ssi_if_eligible_baseline": 1,
        }
    )
    chunk = run / "chunk.h5"
    source = pd.DataFrame(
        {
            "person_id": ids,
            "person_marital_unit_id": ids,
            "person_source_id": ids,
            "person_household_id": ids,
            "age": people.age,
            "A_MARITL": [7, 1, 4, 5, 7, 7, 7],
            "SSI_VAL": [0, 0, 0, 0, 0, 10 if reporter else 0, 0],
            "SS_VAL": [0, 100, 0, 10 if affected else 0, 0, 0, 0],
            **dict.fromkeys(admin_checks.SOCIAL_SECURITY_COLUMNS, 0),
            "social_security_retirement": [0, 100, 0, 0, 0, 0, 0],
        }
    )
    if split:
        # Split 0.0002 of each band's current-law weight between two people.
        # The default parser loses the last digit of the larger weight and
        # would put both G1 counts and G3 just below their inclusive limits.
        for row in (0, 1):
            for weight in (0.00010000000000001, 0.00009999999999999):
                key = len(people)
                for table in (people, diagnostics, source):
                    table.loc[key] = table.loc[row]
                    table.loc[key, "person_id"] = key
                people.loc[key, "person_weight"] = weight
                households.loc[key] = [key, weight]
                people.loc[key, "household_id"] = key
                diagnostics.loc[key, ["household_id", "marital_unit_id"]] = key
                source.loc[
                    key,
                    [
                        "person_household_id",
                        "person_marital_unit_id",
                        "person_source_id",
                    ],
                ] = key
    people.to_csv(run / "persons.csv.gz", index=False)
    households.to_csv(run / "households.csv.gz", index=False)
    diagnostics.to_csv(run / "persons_diagnostics.csv.gz", index=False)
    with pd.HDFStore(chunk, "w") as store:
        store.put("person", source)
        store.put("household", households)
    if not frame.exists():
        # All assembled tables, chunks and counts agree even when the
        # certified frame includes a record left out of the partition.
        if omitted == "person":
            extra = source.iloc[[0]].assign(person_id=99)
            source = pd.concat([source, extra], ignore_index=True)
        if omitted == "household":
            households.loc[0, "household_id"] = 99
            source.loc[0, "person_household_id"] = 99
        with pd.HDFStore(frame, "w") as store:
            store.put("person", source)
            store.put("household", households)
    digest = gate.sha256_file(frame)
    chunk_digest = gate.sha256_file(chunk)
    counts = {"person_count": len(people), "household_count": len(households)}
    output_hashes = {
        name: gate.sha256_file(run / name) for name in run_receipt.TABLES
    }
    code = run_receipt.code_digest()
    metadata = {
        "provenance": {
            "analysis_year": 2026,
            "bundle_id": "us-test",
            "policyengine_version": "test",
            "model_package": "policyengine-us",
            "model_version": "1",
            "dataset": "tiny",
            "dataset_build_id": "build",
            "dataset_sha256": digest,
            "code_commit": "abc",
        },
        "diagnostics": {
            **counts,
            "code_digest": code,
            "chunk_paths": [str(chunk)],
            "chunks": [{"path": str(chunk), "sha256": chunk_digest, **counts}],
            "chunk_count": 1,
            "source_sha256": digest,
            "bundle_manifest_sha256": "a" * 64,
            "variant": None,
            "variant_source_sha256": None,
            "output_weight_year": 2026,
            "workers": [
                {
                    "scenario": scenario,
                    "chunk": str(chunk),
                    "chunk_sha256": chunk_digest,
                    "bundle_id": "us-test",
                    "bundle_manifest_sha256": "a" * 64,
                    "code_digest": code,
                    "output_sha256": output_hashes,
                    "variant": None,
                    "variant_source_sha256": None,
                }
                for scenario in microcosm_run.SCENARIOS
            ],
        },
    }
    (run / "run_metadata.json").write_text(json.dumps(metadata))
    run_receipt.write_receipt(run)


@pytest.fixture
def inputs(tmp_path, monkeypatch, request):
    run, frame = tmp_path / "run", tmp_path / "frame.h5"
    make_run(run, frame, **getattr(request, "param", {}))
    # Stand in for the packaged release, without importing the engine.
    release = SimpleNamespace(
        bundle_id="us-test",
        source_sha256="a" * 64,
        policyengine_version="test",
        model_package=SimpleNamespace(name="policyengine-us", version="1"),
        default_dataset="tiny",
        certified_data_artifact=SimpleNamespace(build_id="build"),
        datasets={"tiny": SimpleNamespace(sha256=gate.sha256_file(frame))},
    )
    monkeypatch.setattr(gate, "_certified_release", lambda: release)
    review = tmp_path / "review.md"
    review.write_text("VERDICT: APPROVE with notes\n")
    return run, frame, review


def gate_cli(inputs, output):
    run, frame, review = inputs
    return gate.main(
        [
            str(run),
            "--out-dir",
            str(output),
            "--frame",
            str(frame),
            "--review",
            str(review),
        ]
    )


def test_cli_writes_a_verified_pass_then_fails_closed(
    inputs, tmp_path, capsys
):
    run, _, _ = inputs
    output = tmp_path / "out"
    assert gate_cli(inputs, output) == 0
    result = json.loads((output / "gate.json").read_text())
    assert result["passed"] is True
    assert result["run"]["receipt_sha256"] == gate.sha256_file(
        run / run_receipt.RECEIPT_FILE
    )
    assert (output / "gate.md").read_text() == capsys.readouterr().out
    assert {path.stem for path in output.glob("*.csv")} == {
        writer.__name__ for writer in admin_checks.CHECK_TABLES
    }
    for item in result["items"].values():
        assert item["status"] == "pass"
        assert item.keys() >= {"measured", "benchmark", "threshold", "source"}
    assert gate.main([str(run), "--out-dir", str(output)]) == 1
    result = json.loads((output / "gate.json").read_text())
    assert result["passed"] is False
    assert "population coverage" in result["note"]
    for key in ("G4", "G6"):
        assert result["items"][key]["status"] == "unknown"


@pytest.mark.parametrize("name", [*run_receipt.FILES, "chunk.h5"])
def test_refuse_mixed_runs(inputs, name):
    run, _, _ = inputs
    (run / name).write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs from the run receipt"):
        gate.evaluate_gate(*inputs)


def test_cli_refuses_a_mismatch_before_writing(inputs, tmp_path, capsys):
    run, _, _ = inputs
    (run / run_receipt.RECEIPT_FILE).write_text("{}")
    output = tmp_path / "out"
    with pytest.raises(SystemExit) as caught:
        gate_cli(inputs, output)
    assert caught.value.code == 2
    assert "malformed run receipt" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize(
    "inputs",
    [{"weights": [3905779, 1500000, 1500000, 10, 90, 10, 90]}],
    indirect=True,
)
def test_one_bad_age_band_blocks_approval(inputs):
    result = gate.evaluate_gate(*inputs)
    assert not result["passed"]
    counts = result["items"]["G1"]
    assert counts["status"] == "fail"
    assert counts["by_age"] == {"18-64": "pass", "65+": "fail"}


def test_missing_chunk_cannot_supply_measurements(inputs):
    run, _, _ = inputs
    (run / "chunk.h5").unlink()
    with pytest.raises(ValueError, match="chunk.*missing"):
        gate.evaluate_gate(*inputs)


@pytest.mark.parametrize("provenance", [{}, {"dataset_sha256": ""}, None])
def test_g4_needs_the_runs_dataset_hash(inputs, provenance):
    run, _, _ = inputs
    path = run / "run_metadata.json"
    metadata = json.loads(path.read_text())
    metadata["provenance"] = provenance
    path.write_text(json.dumps(metadata))
    run_receipt.write_receipt(run)
    if provenance is None:
        with pytest.raises(ValueError, match="provenance"):
            gate.evaluate_gate(*inputs)
        return
    result = gate.evaluate_gate(*inputs)
    assert not result["passed"]
    assert "no dataset SHA-256" in result["note"]
    assert result["items"]["G4"]["status"] == "unknown"


def test_unverified_run_still_checks_the_frame(inputs, tmp_path):
    run, _, review = inputs
    (run / run_receipt.RECEIPT_FILE).unlink()
    other = write_frame(tmp_path / "other.h5", storage="fixed")
    result = gate.evaluate_gate(run, other, review)
    assert result["items"]["G4"]["status"] == "unknown"
    assert "SHA-256" in result["note"]


def test_g4_rejects_a_frame_from_another_run(inputs, tmp_path):
    run, _, review = inputs
    other = write_frame(tmp_path / "other.h5", storage="fixed")
    result = gate.evaluate_gate(run, other, review)
    assert not result["passed"]
    assert "SHA-256" in result["note"]
    assert result["items"]["G4"]["status"] == "unknown"


@pytest.mark.parametrize(
    "inputs", [{"omitted": "person"}, {"omitted": "household"}], indirect=True
)
def test_frame_coverage_requires_both_id_sets(inputs):
    report = gate.evaluate_gate(*inputs)
    assert not report["passed"]
    assert "population coverage" in report["note"]
    assert report["items"]["G4"]["status"] == "unknown"
    for key in ("G1", "G2", "G3", "G5", "G6"):
        assert report["items"][key]["status"] == "pass"


@pytest.mark.parametrize(
    "row",
    [
        None,
        "18-64,ten_twenty,nan,100",
        "18-64,ten_twenty,0,0",
        "18-64,no_limit,2,100",
        "18-64,ten_twenty,-10,100",
    ],
)
def test_missing_or_invalid_share_is_unknown(tmp_path, row):
    if row is not None:
        (tmp_path / gate.REPORTING_TABLE).write_text(
            "age_band,scenario,share_pct,recipients,reporting_ssi_in_cps\n"
            + row
            + ",0",
        )
    assert gate._items(tmp_path, None, None)["G5"]["status"] == "unknown"


@pytest.mark.parametrize(
    ("content", "status"),
    [
        ("VERDICT: SHIP\n", "pass"),
        ("VERDICT: APPROVE — reviewed\n", "pass"),
        ("VERDICT: REVISE\nVERDICT: APPROVE\n", "fail"),
        ("  VERDICT: SHIP", "fail"),
        (None, "unknown"),
    ],
)
def test_review_only_uses_first_line(tmp_path, content, status):
    review = tmp_path / "review"
    if content is not None:
        review.write_text(content)
    assert gate._review(review)["status"] == status


def test_committed_checks_are_diagnostic_only(tmp_path):
    assert (
        gate.main(
            ["--archived-checks", str(ARCHIVE), "--out-dir", str(tmp_path)]
        )
        == 1
    )
    report = json.loads((tmp_path / "gate.json").read_text())
    assert not report["passed"]
    assert "Unverified" in report["note"]
    items = report["items"]
    assert items["G1"]["status"] == "pass"
    assert items["G3"]["benchmark"] == 57.13
    for key, expected in [("G2", 53.85), ("G3", 16.09), ("G5", 15.24)]:
        assert items[key]["status"] == "fail"
        assert round(items[key]["measured"], 2) == expected
    assert items["G4"]["status"] == items["G6"]["status"] == "unknown"


def test_release_preview_uses_the_gates_benchmarks(capsys):
    assert gate.main(["--release-holdouts", str(HOLDOUTS)]) == 0
    preview = gate.release_preview(HOLDOUTS)
    assert preview["passed"] is None
    assert "preview" in capsys.readouterr().out
    items = preview["items"]
    assert set(items) == {"G1", "G3", "G4"}
    for item in items.values():
        assert item["status"] == "fail"
        assert item["difference"] in gate.markdown(preview)
    assert items["G1"]["by_age"] == {"18-64": "fail", "65+": "pass"}
    assert round(items["G1"]["measured"]["18-64"]) == 4_748_357
    assert items["G1"]["benchmark"] == gate.COUNTS
    assert round(items["G3"]["measured"], 1) == 37.9
    assert items["G3"]["benchmark"] == gate.OVERLAP_PCT
    assert round(items["G4"]["measured"], 1) == 70.4
    assert items["G4"]["benchmark"] == gate.MARRIED_PCT
    # The build's own references appear as context only.
    assert "56.16%" in items["G4"]["difference"]
    assert "57.13%" in items["G3"]["difference"]


def test_a_build_cannot_move_the_preview_benchmark(tmp_path):
    for file in HOLDOUTS.glob("*.json"):
        data = json.loads(file.read_text())
        for band in data.get("age_bands") or []:
            # Retarget every band to what the build delivered or measured.
            if "selected_recipient_weight" in band:
                band["target"] = band["selected_recipient_weight"]
            if "share" in band:
                band["benchmark_share"] = band["share"]
        marital = data.get("marital_status_65_plus") or {}
        for sex in marital.get("by_sex") or []:
            for status in sex["statuses"]:
                status["benchmark_share"] = status["share"]
        (tmp_path / file.name).write_text(json.dumps(data))
    items = gate.release_preview(tmp_path)["items"]
    assert items["G1"]["by_age"] == {"18-64": "fail", "65+": "pass"}
    assert items["G3"]["status"] == items["G4"]["status"] == "fail"


def test_release_diagnostics_missing_is_unknown(tmp_path):
    items = gate.release_preview(tmp_path)["items"]
    assert all(item["status"] == "unknown" for item in items.values())
    for file in HOLDOUTS.glob("*.json"):
        (tmp_path / file.name).write_text(
            '{"age_bands": null, "marital_status_65_plus": null}'
        )
    items = gate.release_preview(tmp_path)["items"]
    assert all(item["status"] == "unknown" for item in items.values())


def test_copied_passing_table_cannot_override_failing_run(inputs, tmp_path):
    passing, frame, review = inputs
    run = tmp_path / "affected"
    make_run(run, frame, affected=True)
    before = gate.evaluate_gate(run, frame, review)
    assert before["items"]["G2"]["measured"] == 10
    assert not before["passed"]
    # Include the original passing receipt digest along with every CSV.
    admin_checks.run_checks(passing, passing / "checks")
    shutil.copytree(passing / "checks", run / "checks")
    output = tmp_path / "gate"
    assert gate_cli((run, frame, review), output) == 1
    assert json.loads((output / "gate.json").read_text()) == before
    assert (output / gate.ERASED_TABLE).read_bytes() != (
        run / "checks" / gate.ERASED_TABLE
    ).read_bytes()


@pytest.mark.parametrize("inputs", [{"affected": True}], indirect=True)
@pytest.mark.parametrize(
    "problem",
    ["swapped", "denominator", "baseline", "decomposition", "marital"],
)
def test_inconsistent_computed_tables_block_gate(inputs, monkeypatch, problem):
    def inconsistent(run):
        tables = admin_checks.compute_checks(run)
        table = tables[Path(gate.ERASED_TABLE).stem]
        if problem == "swapped":
            # Even the denominators happen to coincide for these two bands.
            table.loc[[1, 2], "age_band"] = ["65 or older", "18-64"]
        elif problem == "denominator":
            table.loc[2, "new_recipients"] = 1000
            table.loc[2, "share_pct"] = 1
        elif problem == "baseline":
            table = tables[Path(gate.REPORTING_TABLE).stem]
            table.loc[1, "recipients"] = 3905780
        elif problem == "decomposition":
            tables["new_recipient_decomposition"].loc[
                2, "model_new_recipients"
            ] = 1000
        else:
            tables["new_recipients_by_marital_status"].loc[
                2, "new_recipients"
            ] = 1000
        return tables

    monkeypatch.setattr(gate, "compute_checks", inconsistent)
    with pytest.raises(ValueError, match="age bands|denominators"):
        gate.evaluate_gate(*inputs)


def test_legacy_receipt_preserves_unverified_readings(inputs, tmp_path):
    run, _, _ = inputs
    (run / run_receipt.RECEIPT_FILE).unlink()
    assert gate_cli(inputs, tmp_path) == 1
    report = json.loads((tmp_path / "gate.json").read_text())
    assert "Unverified" in report["note"]
    assert not report["passed"]
    assert report["items"]["G1"]["measured"] == gate.COUNTS
    assert report["items"]["G4"]["measured"] == 56
    assert all(i["status"] == "unknown" for i in report["items"].values())
    assert set(report["items"]["G1"]["by_age"].values()) == {"unknown"}


def test_review_rejects_duplicate_json_keys(inputs):
    review = inputs[2].with_suffix(".json")
    review.write_text('{"verdict":"REVISE","verdict":"APPROVE"}')
    with pytest.raises(ValueError, match="duplicate JSON key"):
        gate.evaluate_gate(*inputs[:2], review)


@pytest.mark.parametrize("legacy", [False, True])
def test_duplicate_variant_in_run_metadata(inputs, legacy):
    run, _, _ = inputs
    metadata = run / run_receipt.METADATA_FILE
    raw = metadata.read_text().replace(
        '"variant": null', '"variant":"resource_deeming","variant":null', 1
    )
    metadata.write_text(raw)
    if legacy:
        (run / run_receipt.RECEIPT_FILE).unlink()
        with pytest.raises(ValueError, match="duplicate JSON key 'variant'"):
            gate.evaluate_gate(*inputs)
    else:
        # A malformed file can neither retain nor get a fresh receipt.
        with pytest.raises(ValueError, match="differs from the run receipt"):
            gate.evaluate_gate(*inputs)
        with pytest.raises(ValueError, match="duplicate JSON key 'variant'"):
            run_receipt.write_receipt(run)


@pytest.mark.parametrize(
    "table,items,content",
    [
        (
            gate.SOCIAL_SECURITY_TABLE,
            ["G1", "G3"],
            "scenario,age_band,policyengine_recipients,"
            "policyengine_with_social_security,policyengine_share_pct\n"
            "no_limit,18-64,3905779,0,0\nno_limit,65 or older,2382142,"
            "1191071,50\n",
        ),
        (
            gate.SOCIAL_SECURITY_TABLE,
            ["G3"],
            "age_band,policyengine_recipients,"
            "policyengine_with_social_security,"
            "policyengine_share_pct\n18-64,3905779,0,0\n"
            "65 or older,2382142,0,50\n",
        ),
        (
            gate.ERASED_TABLE,
            ["G2"],
            "scenario,age_band,new_recipients,with_erased_social_security,"
            "share_pct\nten_twenty,65 or older,100,10,1\n",
        ),
        (
            gate.REPORTING_TABLE,
            ["G5"],
            "scenario,age_band,recipients,reporting_ssi_in_cps,share_pct,"
            "share_pct\nten_twenty,18-64,100,1,95,1\n",
        ),
        (
            gate.REPORTING_TABLE,
            ["G5"],
            "scenario,age_band,recipients,reporting_ssi_in_cps,share_pct\n"
            "ten_twenty,18-64,100,95,1\n",
        ),
        (
            gate.REPORTING_TABLE,
            ["G5"],
            "scenario,age_band,recipients,share_pct\nten_twenty,18-64,100,1\n",
        ),
        (
            gate.REPORTING_TABLE,
            ["G5"],
            "scenario,age_band,recipients,reporting_ssi_in_cps,share_pct\n"
            "ten_twenty,18-64,100,1,1,extra\n",
        ),
        (
            gate.ERASED_TABLE,
            ["G2"],
            "scenario,age_band,new_recipients,with_erased_social_security,"
            "share_pct\nten_twenty,65 or older,100,1,1\n"
            "ten_twenty,65 or older,100,1,1\n",
        ),
    ],
)
def test_malformed_archive_csv_is_unknown(tmp_path, table, items, content):
    (tmp_path / table).write_text(content)
    readings = gate._items(tmp_path, None, None)
    assert all(readings[key]["status"] == "unknown" for key in items)


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("provenance", "analysis_year", 2025),
        ("diagnostics", "variant", "resource_deeming"),
        ("provenance", "dataset_sha256", "f" * 64),
        ("diagnostics", "source_sha256", "e" * 64),
        ("provenance", "bundle_id", "us-other"),
        ("diagnostics", "workers", []),
        ("worker", "scenario", "no_limit"),
        ("worker", "chunk_sha256", "a" * 64),
        ("worker", "variant", "resource_deeming"),
        ("worker", "bundle_id", "us-other"),
    ],
)
def test_requires_certified_baseline_even_after_refresh(
    inputs, section, field, value
):
    run, _, _ = inputs
    path = run / "run_metadata.json"
    data = json.loads(path.read_text())
    target = (
        data["diagnostics"]["workers"][0]
        if section == "worker"
        else data[section]
    )
    target[field] = value
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="differs from the run receipt"):
        gate.evaluate_gate(*inputs)
    run_receipt.write_receipt(run)
    report = gate.evaluate_gate(*inputs)
    assert not report["passed"]
    assert report["items"]["G1"]["status"] == "unknown"


@pytest.mark.parametrize(
    "problem", ["missing", "empty", "duplicate", "basename", "count", "chunks"]
)
def test_requires_unique_complete_chunks(inputs, problem):
    run, _, _ = inputs
    path = run / "run_metadata.json"
    data = json.loads(path.read_text())
    d = data["diagnostics"]
    chunk = d["chunk_paths"][0]
    if problem == "missing":
        del d["chunk_paths"]
    elif problem == "empty":
        d.update(chunk_paths=[], chunk_count=0)
    elif problem == "count":
        d["chunk_count"] = 2
    elif problem == "chunks":
        d["chunks"][0]["path"] = "other.h5"
    else:
        other = chunk
        if problem == "basename":
            directory = run / "other"
            directory.mkdir()
            other = str(shutil.copy(chunk, directory))
        d.update(chunk_paths=[chunk, other], chunk_count=2)
    path.write_text(json.dumps(data))
    if problem in ("missing", "empty", "duplicate"):
        with pytest.raises(ValueError, match="chunk"):
            run_receipt.write_receipt(run)
        with pytest.raises(ValueError, match="differs"):
            gate.evaluate_gate(*inputs)
        return
    run_receipt.write_receipt(run)
    with pytest.raises(ValueError, match="chunk"):
        admin_checks.run_checks(run, run / "checks")
    if problem == "count":
        with pytest.raises(ValueError, match="chunk_count"):
            gate.evaluate_gate(*inputs)
    else:
        assert not gate.evaluate_gate(*inputs)["passed"]


def test_failed_verification_removes_previous_approval(inputs, tmp_path):
    run, _, _ = inputs
    output = tmp_path / "out"
    assert gate_cli(inputs, output) == 0
    first = json.loads((output / "gate.json").read_text())
    digest = gate.sha256_file(run / "run_metadata.json")
    assert first["passed"] is True
    assert first["run"]["metadata_sha256"] == digest
    assert digest in (output / "gate.md").read_text()
    (run / "persons.csv.gz").write_bytes(b"changed")
    with pytest.raises(SystemExit) as error:
        gate_cli(inputs, output)
    assert error.value.code == 2
    assert not (output / "gate.json").exists()
    assert not (output / "gate.md").exists()


@pytest.mark.parametrize(
    "problem",
    [
        "one_manifest",
        "wrong_manifest",
        "absent_manifests",
        "missing_output",
        "partial_output",
        "chunk_hash",
        "missing_chunks",
        "missing_code",
        "wrong_code",
        "legacy_workers",
    ],
)
def test_modern_receipts_are_required(inputs, problem):
    run, _, _ = inputs
    path = run / "run_metadata.json"
    data = json.loads(path.read_text())
    diagnostics = data["diagnostics"]
    workers = diagnostics["workers"]
    if problem == "one_manifest":
        workers[0]["bundle_manifest_sha256"] = "b" * 64
    elif problem in ("wrong_manifest", "absent_manifests"):
        for record in [diagnostics, *workers]:
            if problem == "wrong_manifest":
                record["bundle_manifest_sha256"] = "b" * 64
            else:
                del record["bundle_manifest_sha256"]
    elif problem == "missing_output":
        del workers[0]["output_sha256"]
    elif problem == "partial_output":
        del workers[0]["output_sha256"]["households.csv.gz"]
    elif problem == "chunk_hash":
        diagnostics["chunks"][0]["sha256"] = "b" * 64
    elif problem == "missing_chunks":
        del diagnostics["chunks"]
    elif problem == "missing_code":
        del workers[0]["code_digest"]
    elif problem == "wrong_code":
        workers[0]["code_digest"] = "b" * 64
    else:
        release = gate._certified_release()
        release.bundle_id = data["provenance"]["bundle_id"] = "us-6.2.5"
        release.policyengine_version = data["provenance"][
            "policyengine_version"
        ] = "6.2.5"
        del diagnostics["variant"]
        for worker in workers:
            del worker["bundle_id"]
            del worker["variant"]
    path.write_text(json.dumps(data))
    run_receipt.write_receipt(run)
    report = gate.evaluate_gate(*inputs)
    assert not report["passed"]
    assert report["items"]["G1"]["status"] == "unknown"


def test_gate_refuses_a_busy_run(inputs, tmp_path):
    with run_receipt.run_lock(inputs[0], exclusive=True):
        with pytest.raises(SystemExit) as error:
            gate_cli(inputs, tmp_path)
    assert error.value.code == 2
    assert not (tmp_path / "gate.json").exists()
