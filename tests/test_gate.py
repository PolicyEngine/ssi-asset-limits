import json
import shutil
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from ssi_asset_limits import admin_checks, gate
from ssi_asset_limits.admin_checks import FINGERPRINT_FILE
from ssi_asset_limits.publish import held_out_checks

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
    ("key", "table", "band", "column", "limit"),
    [
        ("G2", gate.ERASED_TABLE, "65 or older", "new_recipients", 2),
        ("G5", gate.REPORTING_TABLE, "18-64", "recipients", 5),
    ],
)
def test_fewer_than_means_the_limit_itself_fails(
    inputs, key, table, band, column, limit
):
    _, checks, _, _ = inputs
    numerator = gate.MEASURES[table][0]
    replace_table(
        checks,
        table,
        f"age_band,scenario,share_pct,{column},{numerator}\n"
        f"{band},ten_twenty,{limit},100,{limit}\n",
    )
    report = gate.evaluate_gate(*inputs)
    assert report["items"][key]["status"] == "fail"
    assert f"<{limit}%" in gate.markdown(report)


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


def make_run(run, frame, *, affected=False):
    """A complete, tiny runner output with three receipts per chunk."""
    run.mkdir()
    ids = range(6)
    people = pd.DataFrame(
        {
            "person_id": ids,
            "household_id": ids,
            "person_weight": [3905779, 1300000, 1082142, 90, 10, 100],
            "age": [35, 71, 75, 68, 78, 50],
            "ssi_countable_resources": [0, 0, 0, 2500, 2500, 2500],
            "ssi_baseline": [100, 100, 100, 0, 0, 0],
            "ssi_ten_twenty": 100,
            "ssi_no_limit": 100,
        }
    )
    people.to_csv(run / "persons.csv.gz", index=False)
    pd.DataFrame(
        {
            "person_id": ids,
            "is_ssi_eligible_no_limit": 1,
            "ssi_amount_if_eligible_no_limit": 500,
            "ssi_countable_income_no_limit": 400,
            "meets_ssi_resource_test_baseline": [1, 1, 1, 0, 0, 0],
            "meets_ssi_resource_test_ten_twenty": 1,
            "meets_ssi_resource_test_no_limit": 1,
            "is_ssi_aged_blind_disabled_baseline": 1,
            "meets_ssi_disability_criteria_baseline": 1,
            "takes_up_ssi_if_eligible_baseline": 1,
        }
    ).to_csv(run / "persons_diagnostics.csv.gz", index=False)
    chunk = run / "chunk.h5"
    pd.DataFrame(
        {
            "person_id": ids,
            "person_marital_unit_id": ids,
            "person_source_id": ids,
            "SSI_VAL": 0,
            "SS_VAL": [0, 100, 0, 0, 10 if affected else 0, 0],
            **dict.fromkeys(admin_checks.SOCIAL_SECURITY_COLUMNS, 0),
            "social_security_retirement": [0, 100, 0, 0, 0, 0],
        }
    ).to_hdf(chunk, key="person")
    digest = gate.sha256_file(frame)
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
            "chunk_paths": [str(chunk)],
            "person_count": len(people),
            "chunk_count": 1,
            "source_sha256": digest,
            "variant": None,
            "workers": [
                {
                    "scenario": scenario,
                    "chunk": str(chunk),
                    "chunk_sha256": gate.sha256_file(chunk),
                    "bundle_id": "us-test",
                }
                for scenario in gate.SCENARIOS
            ],
        },
    }
    (run / "run_metadata.json").write_text(json.dumps(metadata))
    admin_checks.run_checks(run, run / "checks")


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    base = tmp_path_factory.mktemp("sample")
    frame = write_frame(base / "frame.h5")
    make_run(base / "run", frame)
    return base / "run", frame


@pytest.fixture
def inputs(tmp_path, sample, monkeypatch):
    source, frame = sample
    # Stand in for the packaged release, without importing the engine.
    release = SimpleNamespace(
        bundle_id="us-test",
        policyengine_version="test",
        model_package=SimpleNamespace(name="policyengine-us", version="1"),
        default_dataset="tiny",
        certified_data_artifact=SimpleNamespace(build_id="build"),
        datasets={"tiny": SimpleNamespace(sha256=gate.sha256_file(frame))},
    )
    monkeypatch.setattr(gate, "_certified_release", lambda: release)
    run = shutil.copytree(source, tmp_path / "run")
    path = run / "run_metadata.json"
    path.write_text(path.read_text().replace(str(source), str(run)))
    checks = run / "checks"
    refresh_metadata(run, checks)
    review = tmp_path / "review.md"
    review.write_text("VERDICT: APPROVE with notes\n")
    return run, checks, frame, review


def refresh_metadata(run, checks):
    receipt = checks / FINGERPRINT_FILE
    data = json.loads(receipt.read_text())
    data["inputs"]["run_metadata.json"] = gate.sha256_file(
        run / "run_metadata.json"
    )
    receipt.write_text(json.dumps(data))


def replace_table(checks, name, content):
    # Exercise the parser even when the malformed file's hash is recorded.
    (checks / name).write_text(content)
    receipt = checks / FINGERPRINT_FILE
    data = json.loads(receipt.read_text())
    data["tables"][name] = gate.sha256_file(checks / name)
    receipt.write_text(json.dumps(data))


def test_cli_writes_a_verified_pass_then_fails_closed(
    inputs, tmp_path, capsys
):
    run, checks, frame, review = inputs
    output = tmp_path / "out"
    args = [str(run), "--checks-dir", str(checks), "--out-dir", str(output)]
    assert (
        gate.main(args + ["--frame", str(frame), "--review", str(review)]) == 0
    )
    result = json.loads((output / "gate.json").read_text())
    assert result["passed"] is True
    assert (output / "gate.md").read_text() == capsys.readouterr().out
    for item in result["items"].values():
        assert item["status"] == "pass"
        assert item.keys() >= {"measured", "benchmark", "threshold", "source"}
    assert gate.main(args) == 1
    result = json.loads((output / "gate.json").read_text())
    assert result["passed"] is False
    for key in ("G4", "G6"):
        assert result["items"][key]["status"] == "unknown"


@pytest.mark.parametrize("name", ["persons.csv.gz", "chunk.h5"])
def test_refuse_mixed_runs(inputs, name):
    run, checks, _, _ = inputs
    (run / name).write_bytes(b"changed")
    with pytest.raises(ValueError, match="different run"):
        gate.evaluate_gate(*inputs)


def test_cli_refuses_a_mismatch_before_writing(inputs, tmp_path, capsys):
    run, checks, _, _ = inputs
    (checks / FINGERPRINT_FILE).write_text("{}")
    output = tmp_path / "out"
    with pytest.raises(SystemExit) as caught:
        gate.main(
            [str(run), "--checks-dir", str(checks), "--out-dir", str(output)]
        )
    assert caught.value.code == 2
    assert "different run" in capsys.readouterr().err
    assert not output.exists()


def test_one_bad_age_band_blocks_approval(inputs):
    _, checks, _, _ = inputs
    path = checks / gate.SOCIAL_SECURITY_TABLE
    replace_table(
        checks,
        path.name,
        "age_band,policyengine_recipients,"
        "policyengine_with_social_security,"
        "policyengine_share_pct\n18-64,3905779,0,0\n"
        "65 or older,3000000,1500000,50\n",
    )
    result = gate.evaluate_gate(*inputs)
    assert not result["passed"]
    counts = result["items"]["G1"]
    assert counts["status"] == "fail"
    assert counts["by_age"] == {"18-64": "pass", "65+": "fail"}


def test_unverifiable_fingerprint_cannot_supply_measurements(inputs):
    run, _, _, _ = inputs
    (run / "chunk.h5").unlink()
    report = gate.evaluate_gate(*inputs)
    assert not report["passed"]
    for key in ("G1", "G2", "G3", "G5"):
        assert report["items"][key]["status"] == "unknown"


@pytest.mark.parametrize("provenance", [{}, {"dataset_sha256": ""}, None])
def test_g4_needs_the_runs_dataset_hash(inputs, provenance):
    run, checks, frame, review = inputs
    path = run / "run_metadata.json"
    metadata = json.loads(path.read_text())
    metadata["provenance"] = provenance
    path.write_text(json.dumps(metadata))
    refresh_metadata(run, checks)
    result = gate.evaluate_gate(run, checks, frame, review)
    assert not result["passed"]
    assert "no dataset SHA-256" in result["note"]
    assert result["items"]["G4"]["status"] == "unknown"


def test_unverified_run_still_checks_the_frame(inputs, tmp_path):
    run, checks, _, review = inputs
    (run / "chunk.h5").unlink()
    other = write_frame(tmp_path / "other.h5", storage="fixed")
    result = gate.evaluate_gate(run, checks, other, review)
    assert result["items"]["G4"]["status"] == "unknown"
    assert "SHA-256" in result["note"]


def test_g4_rejects_a_frame_from_another_run(inputs, tmp_path):
    run, checks, _, review = inputs
    other = write_frame(tmp_path / "other.h5", storage="fixed")
    result = gate.evaluate_gate(run, checks, other, review)
    assert not result["passed"]
    assert "SHA-256" in result["note"]
    assert result["items"]["G4"]["status"] == "unknown"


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
def test_missing_or_invalid_share_is_unknown(inputs, row):
    _, checks, _, _ = inputs
    path = checks / gate.REPORTING_TABLE
    if row is None:
        path.unlink()
    else:
        replace_table(
            checks,
            path.name,
            "age_band,scenario,share_pct,recipients,reporting_ssi_in_cps\n"
            + row
            + ",0",
        )
    report = gate.evaluate_gate(*inputs)
    assert not report["passed"]
    assert report["items"]["G5"]["status"] == "unknown"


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
    _, passing, frame, review = inputs
    run = tmp_path / "affected"
    make_run(run, frame, affected=True)
    checks = run / "checks"
    report = gate.evaluate_gate(run, checks, frame, review)
    assert report["items"]["G2"]["measured"] == 10
    assert not report["passed"]
    shutil.copyfile(passing / gate.ERASED_TABLE, checks / gate.ERASED_TABLE)
    with pytest.raises(ValueError, match="changed tables"):
        gate.evaluate_gate(run, checks, frame, review)
    with pytest.raises(ValueError, match="changed tables"):
        held_out_checks(checks, run)


def test_all_generated_csvs_are_bound(inputs):
    run, checks, _, _ = inputs
    tables = sorted(checks.glob("*.csv"))
    assert len(tables) == 10
    for path in tables:
        original = path.read_bytes()
        path.write_bytes(original + b"\n")
        with pytest.raises(ValueError, match="changed tables"):
            gate.evaluate_gate(*inputs)
        with pytest.raises(ValueError, match="changed tables"):
            held_out_checks(checks, run)
        path.write_bytes(original)


def test_legacy_receipt_preserves_unverified_readings(inputs):
    run, checks, _, _ = inputs
    path = checks / FINGERPRINT_FILE
    legacy = json.loads(path.read_text())["inputs"]
    del legacy["run_metadata.json"]
    path.write_text(json.dumps(legacy))
    report = gate.evaluate_gate(*inputs)
    assert "Unverified" in report["note"]
    assert not report["passed"]
    assert report["items"]["G1"]["measured"] == gate.COUNTS
    assert report["items"]["G4"]["measured"] == 56
    assert all(i["status"] == "unknown" for i in report["items"].values())
    with pytest.raises(ValueError, match="legacy"):
        held_out_checks(checks, run)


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
def test_malformed_bound_csv_is_unknown(inputs, table, items, content):
    replace_table(inputs[1], table, content)
    report = gate.evaluate_gate(*inputs)
    assert not report["passed"]
    assert all(report["items"][key]["status"] == "unknown" for key in items)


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
    run, checks, _, _ = inputs
    path = run / "run_metadata.json"
    data = json.loads(path.read_text())
    target = (
        data["diagnostics"]["workers"][0]
        if section == "worker"
        else data[section]
    )
    target[field] = value
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="different run"):
        gate.evaluate_gate(*inputs)
    with pytest.raises(ValueError, match="different run"):
        held_out_checks(checks, run)
    refresh_metadata(run, checks)
    report = gate.evaluate_gate(*inputs)
    assert not report["passed"]
    assert report["items"]["G1"]["status"] == "unknown"


@pytest.mark.parametrize(
    "problem", ["missing", "empty", "duplicate", "basename", "count", "chunks"]
)
def test_requires_unique_complete_chunks(inputs, problem):
    run, checks, _, _ = inputs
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
        d["chunks"] = [{"path": "other.h5"}]
    else:
        other = (
            chunk
            if problem == "duplicate"
            else str(run / "other" / "chunk.h5")
        )
        d.update(chunk_paths=[chunk, other], chunk_count=2)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="chunk"):
        gate.evaluate_gate(*inputs)
    with pytest.raises(ValueError, match="chunk"):
        admin_checks.run_checks(run, checks)
    assert not (checks / FINGERPRINT_FILE).exists()


def test_failed_verification_removes_previous_approval(inputs, tmp_path):
    run, checks, frame, review = inputs
    output = tmp_path / "out"
    args = [
        str(run),
        "--checks-dir",
        str(checks),
        "--frame",
        str(frame),
        "--review",
        str(review),
        "--out-dir",
        str(output),
    ]
    assert gate.main(args) == 0
    first = json.loads((output / "gate.json").read_text())
    digest = gate.sha256_file(run / "run_metadata.json")
    assert first["passed"] is True
    assert first["run"]["metadata_sha256"] == digest
    assert digest in (output / "gate.md").read_text()
    (run / "persons.csv.gz").write_bytes(b"changed")
    with pytest.raises(SystemExit) as error:
        gate.main(args)
    assert error.value.code == 2
    assert not (output / "gate.json").exists()
    assert not (output / "gate.md").exists()


def test_only_legacy_workers_may_omit_bundle_ids(inputs):
    run, checks, _, _ = inputs
    path = run / "run_metadata.json"
    data = json.loads(path.read_text())
    manifest = data["diagnostics"]
    workers = manifest["workers"]
    del workers[0]["bundle_id"]
    path.write_text(json.dumps(data))
    refresh_metadata(run, checks)
    assert not gate.evaluate_gate(*inputs)["passed"]

    # The published 6.2.5 records omit every bundle and variant field.
    release = gate._certified_release()
    release.bundle_id = data["provenance"]["bundle_id"] = "us-6.2.5"
    del manifest["variant"]
    for worker in workers[1:]:
        del worker["bundle_id"]
    path.write_text(json.dumps(data))
    refresh_metadata(run, checks)
    assert gate.evaluate_gate(*inputs)["passed"]
