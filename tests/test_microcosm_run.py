"""Run-directory contract tests without importing or running the engine."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from ssi_asset_limits import microcosm_run, run_receipt
from ssi_asset_limits.microcosm_run import (
    _calculate,
    assemble_run,
    validate_run_frames,
    write_run_metadata,
)
from ssi_asset_limits.publish import publish
from ssi_asset_limits.run_receipt import LegacyRun, code_digest

SCENARIOS = ("baseline", "ten_twenty", "no_limit")
DIAGNOSTIC_VARIABLES = (
    "is_ssi_aged_blind_disabled",
    "meets_ssi_resource_test",
    "takes_up_ssi_if_eligible",
    "is_ssi_eligible",
    "is_disabled",
    "meets_ssi_disability_criteria",
)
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


class FakeSimulation:
    """Period metadata and calculation interface without an engine."""

    def __init__(self, definition_period, values):
        self.tax_benefit_system = SimpleNamespace(
            variables={
                "value": SimpleNamespace(definition_period=definition_period)
            }
        )
        self.values = values
        self.calls = []

    def calculate(self, name, period, map_to):
        self.calls.append((name, period, map_to))
        return self.values(period)


def test_monthly_benefits_sum_all_twelve_months():
    simulation = FakeSimulation(
        "month",
        lambda period: np.array([int(period[-2:]), 2 * int(period[-2:])]),
    )
    np.testing.assert_array_equal(
        _calculate(simulation, "value", "person"), [78, 156]
    )
    assert simulation.calls == [
        ("value", f"2026-{month:02d}", "person") for month in range(1, 13)
    ]


def test_monthly_flags_are_fractions_of_true_months():
    simulation = FakeSimulation(
        "month",
        lambda period: np.array([int(period[-2:]) <= 6, True]),
    )
    np.testing.assert_array_equal(
        _calculate(simulation, "value", "person", "flag"), [0.5, 1.0]
    )
    assert len(simulation.calls) == 12


def test_monthly_snapshots_use_only_january():
    simulation = FakeSimulation("month", lambda period: np.array([1, 2]))
    np.testing.assert_array_equal(
        _calculate(simulation, "value", "person", "snapshot"), [1, 2]
    )
    assert simulation.calls == [("value", "2026-01", "person")]


def test_annual_variables_are_calculated_once():
    simulation = FakeSimulation("year", lambda period: np.array([7, 11]))
    np.testing.assert_array_equal(
        _calculate(simulation, "value", "household"), [7, 11]
    )
    assert simulation.calls == [("value", 2026, "household")]


def run_frames():
    """Two people share a household; one gains SSI under both reforms."""
    persons = pd.DataFrame(
        {
            "person_id": [101, 102],
            "household_id": [10, 10],
            "person_weight": [20.0, 20.0],
            "age": [70, 30],
            "ssi_countable_resources": [5_000.0, 0.0],
        }
    )
    households = pd.DataFrame(
        {"household_id": [10], "household_weight": [20.0]}
    )
    diagnostics = persons[["person_id", "household_id"]].copy()
    for scenario in SCENARIOS:
        ssi = [0.0, 6_000.0] if scenario == "baseline" else [4_000.0, 6_000.0]
        persons[f"ssi_{scenario}"] = ssi
        persons[f"in_poverty_{scenario}"] = [scenario == "baseline", False]
        persons[f"in_deep_poverty_{scenario}"] = False
        households[f"household_net_income_{scenario}"] = sum(ssi) + 10_000
        households[f"snap_{scenario}"] = 1_000.0
        households[f"income_tax_{scenario}"] = 0.0
        for variable in DIAGNOSTIC_VARIABLES:
            diagnostics[f"{variable}_{scenario}"] = [1.0, 0.5]
    return persons, households, diagnostics


def provenance():
    return {
        "analysis_year": 2026,
        "policyengine_version": "6.2.5",
        "bundle_id": "us-6.2.5",
        "model_package": "policyengine-us",
        "model_version": "2.2.1",
        "dataset": "populace_us_2024",
        "dataset_build_id": "populace-us-2024-spm-20260915",
        "dataset_sha256": "a" * 64,
        "generated_at": "2026-10-09T00:00:00+00:00",
        "code_commit": "b" * 40,
        "method_note": "Household batches compute exact population results.",
    }


def test_run_schema_and_receiptless_publish_refused(tmp_path):
    """The summary of a receipted run is checked in test_publish."""
    persons, households, diagnostics = run_frames()
    validate_run_frames(persons, households, diagnostics)
    persons.to_csv(tmp_path / "persons.csv.gz", index=False)
    households.to_csv(tmp_path / "households.csv.gz", index=False)
    diagnostics.to_csv(tmp_path / "persons_diagnostics.csv.gz", index=False)
    metadata_path = write_run_metadata(
        tmp_path,
        provenance(),
        {"chunk_count": 1, "chunk_size": 8_000, "peak_rss_bytes": [123]},
    )
    metadata = json.loads(metadata_path.read_text())
    assert metadata_path == tmp_path / "run_metadata.json"
    assert set(metadata) == {"provenance", "diagnostics"}
    assert set(metadata["provenance"]) == PROVENANCE_FIELDS
    assert metadata["diagnostics"]["chunk_count"] == 1
    with pytest.raises(LegacyRun):
        publish(tmp_path, tmp_path / "public")
    assert not (tmp_path / "public").exists()


@pytest.mark.parametrize(
    ("frame_index", "column"),
    [
        (0, "person_id"),
        (0, "ssi_no_limit"),
        (0, "in_deep_poverty_ten_twenty"),
        (1, "household_weight"),
        (1, "snap_baseline"),
        (2, "is_ssi_eligible_no_limit"),
    ],
)
def test_missing_run_columns_are_rejected(frame_index, column):
    frames = list(run_frames())
    frames[frame_index] = frames[frame_index].drop(columns=column)
    with pytest.raises(ValueError, match=column):
        validate_run_frames(*frames)


@pytest.mark.parametrize("frame_index", [0, 1, 2])
def test_duplicate_entity_rows_are_rejected(frame_index):
    frames = list(run_frames())
    frames[frame_index] = pd.concat(
        [frames[frame_index], frames[frame_index].iloc[:1]], ignore_index=True
    )
    with pytest.raises(ValueError):
        validate_run_frames(*frames)


def test_person_with_unknown_household_is_rejected():
    persons, households, diagnostics = run_frames()
    persons.loc[0, "household_id"] = 999
    with pytest.raises(ValueError):
        validate_run_frames(persons, households, diagnostics)


def test_household_without_any_people_is_rejected():
    persons, households, diagnostics = run_frames()
    extra = households.copy()
    extra["household_id"] = 999
    households = pd.concat([households, extra], ignore_index=True)
    with pytest.raises(ValueError):
        validate_run_frames(persons, households, diagnostics)


@pytest.mark.parametrize(
    ("frame_index", "column", "value"),
    [
        (0, "person_weight", -1.0),
        (1, "household_weight", -1.0),
        (0, "ssi_baseline", np.inf),
        (0, "age", np.nan),
        (1, "household_net_income_no_limit", -np.inf),
        (2, "is_ssi_eligible_baseline", np.nan),
    ],
)
def test_invalid_numerical_values_are_rejected(frame_index, column, value):
    frames = list(run_frames())
    frames[frame_index].loc[0, column] = value
    with pytest.raises(ValueError):
        validate_run_frames(*frames)


@pytest.mark.parametrize("value", [0.5, "False", 2])
def test_poverty_flags_must_be_true_or_false(value):
    persons, households, diagnostics = run_frames()
    persons["in_poverty_baseline"] = persons["in_poverty_baseline"].astype(
        object
    )
    persons.loc[0, "in_poverty_baseline"] = value
    with pytest.raises(ValueError, match="in_poverty_baseline"):
        validate_run_frames(persons, households, diagnostics)


def test_poverty_flags_may_be_zero_or_one():
    persons, households, diagnostics = run_frames()
    persons["in_poverty_baseline"] = persons["in_poverty_baseline"].astype(int)
    validate_run_frames(persons, households, diagnostics)


def test_diagnostics_must_identify_the_same_people():
    persons, households, diagnostics = run_frames()
    diagnostics.loc[0, "person_id"] = 999
    with pytest.raises(ValueError):
        validate_run_frames(persons, households, diagnostics)


def test_diagnostics_row_order_does_not_change_identity():
    persons, households, diagnostics = run_frames()
    validate_run_frames(persons, households, diagnostics.iloc[::-1])


def write_worker_tables(workers, index, scenario, frames):
    destination = workers / f"chunk_{index:04d}" / scenario
    destination.mkdir(parents=True, exist_ok=True)
    for filename, frame in zip(
        ("persons", "households", "persons_diagnostics"), frames
    ):
        columns = [
            column
            for column in frame.columns
            if not any(column.endswith(f"_{other}") for other in SCENARIOS)
            or column.endswith(f"_{scenario}")
        ]
        frame[columns].to_csv(destination / f"{filename}.csv.gz", index=False)


def assembly_receipts(workers, chunk_count):
    receipts = []
    for index in range(chunk_count):
        chunk = workers / f"chunk_{index:04d}.h5"
        chunk.write_bytes(bytes([index]))
        for scenario in SCENARIOS:
            receipts.append(
                write_receipt(
                    workers / chunk.stem / scenario,
                    chunk,
                    scenario,
                    "us-test",
                    "a" * 64,
                )
            )
    return receipts


def test_assembly_joins_scenarios_by_id_and_concatenates_chunks(tmp_path):
    workers = tmp_path / "workers"
    for index in range(2):
        frames = run_frames()
        for frame in frames:
            if "person_id" in frame:
                frame["person_id"] += index * 1_000
            frame["household_id"] += index * 10
        for scenario in SCENARIOS:
            ordered = (
                frames
                if scenario == "baseline"
                else tuple(frame.iloc[::-1] for frame in frames)
            )
            write_worker_tables(workers, index, scenario, ordered)
    out_dir = tmp_path / "run"
    assemble_run(workers, assembly_receipts(workers, 2), out_dir)
    persons = pd.read_csv(out_dir / "persons.csv.gz")
    households = pd.read_csv(out_dir / "households.csv.gz")
    diagnostics = pd.read_csv(out_dir / "persons_diagnostics.csv.gz")
    validate_run_frames(persons, households, diagnostics)
    assert persons["person_id"].tolist() == [101, 102, 1101, 1102]
    assert persons["ssi_ten_twenty"].tolist() == [4_000, 6_000, 4_000, 6_000]
    assert diagnostics["is_ssi_eligible_no_limit"].tolist() == [1, 0.5, 1, 0.5]
    assert persons["person_weight"].sum() == 80
    assert households["household_weight"].sum() == 40


@pytest.mark.parametrize("changed", ["person_id", "person_weight"])
def test_assembly_rejects_scenario_population_changes(tmp_path, changed):
    workers = tmp_path / "workers"
    for scenario in SCENARIOS:
        frames = run_frames()
        if scenario == "no_limit":
            frames[0].loc[0, changed] += 1
        write_worker_tables(workers, 0, scenario, frames)
    receipts = assembly_receipts(workers, 1)
    with pytest.raises(ValueError):
        assemble_run(workers, receipts, tmp_path / "run")


@pytest.mark.parametrize("missing", sorted(PROVENANCE_FIELDS))
def test_metadata_requires_every_app_provenance_field(tmp_path, missing):
    incomplete = provenance()
    del incomplete[missing]
    with pytest.raises(ValueError, match=missing):
        write_run_metadata(tmp_path, incomplete, {})


def test_execution_diagnostics_cannot_leak_into_provenance(tmp_path):
    extra = {**provenance(), "peak_rss_bytes": 123}
    with pytest.raises(ValueError, match="peak_rss_bytes"):
        write_run_metadata(tmp_path, extra, {})


def snapshot(directory):
    """Include empty directories and the digest and size of every file."""
    return {
        path.relative_to(directory): (
            run_receipt.sha256_path(path) if path.is_file() else None
        )
        for path in directory.rglob("*")
    }


@pytest.fixture(params=["_prepare", "_worker"])
def internal_mode(request, tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    (run / run_receipt.LOCK_FILE).touch()
    (run / "chunk_manifest.json").write_bytes(b"original manifest")
    destination = run
    args = ["runner", request.param]
    target = Mock()
    if request.param == "_worker":
        destination = run / "workers" / "chunk_0000" / "baseline"
        args += ["--chunk", "input.h5", "--scenario", "baseline"]
        monkeypatch.setattr(microcosm_run, "run_worker", target)
    else:
        monkeypatch.setattr(microcosm_run, "prepare", target)
    monkeypatch.setattr(sys, "argv", [*args, "--out-dir", str(destination)])
    return run, target


def test_internal_mode_requires_lock_fd(internal_mode, capsys):
    run, target = internal_mode
    before = snapshot(run)
    with pytest.raises(SystemExit) as error:
        microcosm_run.main()
    assert error.value.code != 0
    assert "runner, which holds the run's lock" in capsys.readouterr().err
    target.assert_not_called()
    assert snapshot(run) == before


def test_internal_mode_rejects_outer_lock(internal_mode, capsys):
    run, target = internal_mode
    before = snapshot(run)
    with run_receipt.run_lock(run.parent, exclusive=True) as fd:
        sys.argv.extend(["--lock-fd", str(fd)])
        with pytest.raises(SystemExit) as error:
            microcosm_run.main()
    assert error.value.code != 0
    assert "does not refer to" in capsys.readouterr().err
    target.assert_not_called()
    assert snapshot(run) == before


def test_internal_mode_rejects_competing_fd(internal_mode):
    run, target = internal_mode
    before = snapshot(run)
    with run_receipt.run_lock(run, exclusive=True):
        with (run / run_receipt.LOCK_FILE).open("r+b") as other:
            sys.argv.extend(["--lock-fd", str(other.fileno())])
            with pytest.raises(run_receipt.RunBusy):
                microcosm_run.main()
    target.assert_not_called()
    assert snapshot(run) == before


def test_internal_mode_accepts_inherited_lock(internal_mode):
    run, target = internal_mode
    with run_receipt.run_lock(run, exclusive=True) as fd:
        with os.fdopen(os.dup(fd), "r+b") as inherited:
            sys.argv.extend(["--lock-fd", str(inherited.fileno())])
            microcosm_run.main()
            target.assert_called_once()
        with (
            pytest.raises(run_receipt.RunBusy),
            run_receipt.run_lock(run, exclusive=True),
        ):
            pass


def test_admission_retries_only_gate_failures(monkeypatch):
    from ssi_asset_limits import microcosm_run

    codes = iter([71, 75, 0])
    calls = []
    monkeypatch.setattr(microcosm_run.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(
        microcosm_run,
        "_run_in_group",
        lambda command, lock_fd: calls.append(command) or next(codes),
    )
    microcosm_run._admitted(["_worker"], 7)
    assert len(calls) == 3
    assert calls[0][:3] == [
        "heavy",
        "--mem",
        str(microcosm_run.WORKER_MEM_GIB),
    ]
    assert all(command[-2:] == ["--lock-fd", "7"] for command in calls)

    monkeypatch.setattr(
        microcosm_run, "_run_in_group", lambda command, lock_fd: 1
    )
    with pytest.raises(subprocess.CalledProcessError):
        microcosm_run._admitted(["_worker"], 7)


def test_admission_gives_up_after_the_retry_budget(monkeypatch):
    from ssi_asset_limits import microcosm_run

    calls = []
    monkeypatch.setattr(microcosm_run.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(
        microcosm_run,
        "_run_in_group",
        lambda command, lock_fd: calls.append(command) or 71,
    )
    with pytest.raises(subprocess.CalledProcessError):
        microcosm_run._admitted(["_worker"], 7)
    assert len(calls) == microcosm_run.ADMISSION_RETRIES


def write_receipt(destination, chunk, scenario, bundle_id, manifest_sha256):
    from ssi_asset_limits.microcosm_run import sha256_file

    receipt = {
        "bundle_id": bundle_id,
        "bundle_manifest_sha256": manifest_sha256,
        "scenario": scenario,
        "code_digest": code_digest(),
        "chunk": str(chunk),
        "chunk_sha256": sha256_file(chunk),
        "output_sha256": {
            path.name: sha256_file(path)
            for path in destination.glob("*.csv.gz")
        },
        "peak_rss_gib": 1,
        "code_commit": "a993903",
        "code_dirty": False,
    }
    (destination / "receipt.json").write_text(json.dumps(receipt))
    return receipt


def test_finished_worker_is_recognised_only_for_the_same_chunk(
    tmp_path, us_bundle
):
    from ssi_asset_limits import microcosm_run

    chunk = tmp_path / "chunk_0000.h5"
    chunk.write_bytes(b"first batch")
    destination = tmp_path / "workers" / "chunk_0000" / "baseline"
    destination.mkdir(parents=True)
    assert not microcosm_run._finished(
        destination, chunk, "baseline", us_bundle.bundle_id
    )
    for name in ("persons", "households", "persons_diagnostics"):
        (destination / f"{name}.csv.gz").write_bytes(b"")
    write_receipt(
        destination,
        chunk,
        "baseline",
        us_bundle.bundle_id,
        us_bundle.source_sha256,
    )
    assert microcosm_run._finished(
        destination, chunk, "baseline", us_bundle.bundle_id
    )
    assert not microcosm_run._finished(
        destination, chunk, "no_limit", us_bundle.bundle_id
    )
    assert not microcosm_run._finished(
        destination, chunk, "baseline", "us-other"
    )
    chunk.write_bytes(b"a different batch")
    assert not microcosm_run._finished(
        destination, chunk, "baseline", us_bundle.bundle_id
    )
    chunk.write_bytes(b"first batch")
    (destination / "persons.csv.gz").unlink()
    assert not microcosm_run._finished(
        destination, chunk, "baseline", us_bundle.bundle_id
    )


def test_prepared_requires_the_certified_source_and_chunk_size(tmp_path):
    from ssi_asset_limits import microcosm_run

    digest = "c" * 64
    manifest_path = tmp_path / "chunk_manifest.json"
    assert not microcosm_run._prepared(manifest_path, 8_000, digest)
    chunk = tmp_path / "chunk_0000.h5"
    chunk.write_bytes(b"x")
    manifest = {
        "code_digest": code_digest(),
        "source_sha256": digest,
        "chunk_size": 8_000,
        "chunk_paths": [str(chunk)],
        "chunk_count": 1,
        "chunks": [
            {"path": str(chunk), "sha256": microcosm_run.sha256_file(chunk)}
        ],
    }
    manifest_path.write_text(json.dumps(manifest))
    assert microcosm_run._prepared(manifest_path, 8_000, digest)
    assert not microcosm_run._prepared(manifest_path, 4_000, digest)
    manifest_path.write_text(json.dumps({**manifest, "source_sha256": "0"}))
    assert not microcosm_run._prepared(manifest_path, 8_000, digest)
    manifest_path.write_text(json.dumps(manifest))
    chunk.write_bytes(b"replaced by another bundle")
    assert not microcosm_run._prepared(manifest_path, 8_000, digest)
    chunk.unlink()
    assert not microcosm_run._prepared(manifest_path, 8_000, digest)


def test_variant_workers_are_not_mistaken_for_certified_ones(
    tmp_path, us_bundle
):
    from ssi_asset_limits import microcosm_run

    chunk = tmp_path / "chunk_0000.h5"
    chunk.write_bytes(b"batch")
    destination = tmp_path / "workers" / "chunk_0000" / "baseline"
    destination.mkdir(parents=True)
    for name in ("persons", "households", "persons_diagnostics"):
        (destination / f"{name}.csv.gz").write_bytes(b"")
    receipt = write_receipt(
        destination,
        chunk,
        "baseline",
        us_bundle.bundle_id,
        us_bundle.source_sha256,
    )
    assert microcosm_run._finished(
        destination, chunk, "baseline", us_bundle.bundle_id
    )
    assert not microcosm_run._finished(
        destination, chunk, "baseline", us_bundle.bundle_id, "resource_deeming"
    )
    receipt["variant"] = "resource_deeming"
    (destination / "receipt.json").write_text(json.dumps(receipt))
    # A variant receipt must also name the reform source it ran.
    assert not microcosm_run._finished(
        destination, chunk, "baseline", us_bundle.bundle_id, "resource_deeming"
    )
    receipt["variant_source_sha256"] = microcosm_run.variant_source_sha256(
        "resource_deeming"
    )
    (destination / "receipt.json").write_text(json.dumps(receipt))
    assert microcosm_run._finished(
        destination, chunk, "baseline", us_bundle.bundle_id, "resource_deeming"
    )
    assert not microcosm_run._finished(
        destination, chunk, "baseline", us_bundle.bundle_id
    )
    receipt["variant_source_sha256"] = "0" * 64
    (destination / "receipt.json").write_text(json.dumps(receipt))
    assert not microcosm_run._finished(
        destination, chunk, "baseline", us_bundle.bundle_id, "resource_deeming"
    )


def test_variant_source_hash_is_the_reform_module():
    from ssi_asset_limits import microcosm_run
    from ssi_asset_limits.microcosm_run import sha256_file

    source = (
        Path(microcosm_run.__file__).parent
        / "sensitivity"
        / "ssi_resource_deeming_reform.py"
    )
    assert microcosm_run.variant_source_sha256(
        "resource_deeming"
    ) == sha256_file(source)
    assert microcosm_run.variant_source_sha256(None) is None


def test_unknown_variant_is_refused_before_anything_runs(tmp_path):
    from ssi_asset_limits import microcosm_run

    with pytest.raises(ValueError, match="unknown variant"):
        microcosm_run.run(tmp_path, 8_000, None, "not_a_variant")


def install_bundle(tmp_path, monkeypatch, runtime, model, core, spm):
    """Provide packaged pins and independently mutable installed versions."""
    from ssi_asset_limits import microcosm_run

    release = SimpleNamespace(
        bundle_id=f"us-{runtime}",
        policyengine_version=runtime,
        model_package=SimpleNamespace(name="policyengine-us", version=model),
        certification=SimpleNamespace(
            certified_for_model_version=model, data_build_id="new-build"
        ),
        default_dataset="new_default",
        datasets={
            "new_default": SimpleNamespace(
                path="frames/new.h5", sha256="c" * 64
            )
        },
        certified_data_artifact=SimpleNamespace(
            dataset="new_default", build_id="new-build", sha256="c" * 64
        ),
    )
    versions = {
        "policyengine": runtime,
        "policyengine-us": model,
        "policyengine-core": core,
        "spm-calculator": spm,
    }
    packages = {**versions, "policyengine-uk": "2.102.3"}
    manifest = {
        "bundle_version": runtime,
        "policyengine_version": runtime,
        "data_releases": {"us": release},
        "extras": {
            "us": ["policyengine-core", "policyengine-us", "spm-calculator"]
        },
        "packages": {
            name: {"version": version} for name, version in packages.items()
        },
    }
    path = tmp_path / "policyengine" / "data" / "bundle" / "manifest.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(manifest, default=vars))
    release.source_sha256 = microcosm_run.sha256_file(path)
    monkeypatch.setattr(microcosm_run, "files", tmp_path.joinpath)
    monkeypatch.setitem(
        sys.modules,
        "policyengine.provenance.manifest",
        SimpleNamespace(get_release_manifest={"us": release}.__getitem__),
    )
    monkeypatch.setattr(
        microcosm_run.importlib.metadata, "version", versions.__getitem__
    )
    return release, versions


@pytest.fixture
def us_bundle(tmp_path, monkeypatch):
    """A future certified release, distinct from the published pins."""
    release, _ = install_bundle(
        tmp_path, monkeypatch, "7.0.0", "3.0.0", "4.0.0", "2.0.0"
    )
    return release


@pytest.mark.parametrize(
    ("runtime", "model", "core", "spm"),
    [
        ("6.2.5", "2.2.1", "3.32.10", "1.0.0"),
        ("6.27.1", "2.2.3", "3.43.0", "1.1.0"),
    ],
)
def test_certify_matching_us_runtime(
    tmp_path, monkeypatch, runtime, model, core, spm
):
    from ssi_asset_limits.microcosm_run import _certified_release

    release, _ = install_bundle(
        tmp_path, monkeypatch, runtime, model, core, spm
    )
    assert _certified_release() is release


@pytest.mark.parametrize("package", ["policyengine-core", "spm-calculator"])
def test_refuse_mismatched_us_dependency(tmp_path, monkeypatch, package):
    from ssi_asset_limits.microcosm_run import _certified_release

    _, installed = install_bundle(
        tmp_path, monkeypatch, "6.2.5", "2.2.1", "3.32.10", "1.0.0"
    )
    installed[package] = "9.9.9"
    with pytest.raises(ValueError, match=package):
        _certified_release()


def test_provenance_follows_the_installed_bundle(us_bundle):
    from ssi_asset_limits.microcosm_run import certified_provenance

    actual = certified_provenance()
    assert set(actual) == PROVENANCE_FIELDS
    assert actual["policyengine_version"] == "7.0.0"
    assert actual["bundle_id"] == "us-7.0.0"
    assert actual["model_package"] == "policyengine-us"
    assert actual["model_version"] == "3.0.0"
    assert actual["dataset"] == "new_default"
    assert actual["dataset_build_id"] == "new-build"
    assert actual["dataset_sha256"] == "c" * 64


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("bundle_id", "us-6.2.5"),
        ("source_sha256", "f" * 64),
        ("policyengine_version", "6.2.5"),
        ("model_package.version", "2.2.1"),
        ("certification.certified_for_model_version", "2.2.1"),
        ("certification.data_build_id", "other-build"),
        ("certified_data_artifact", None),
        ("certified_data_artifact.build_id", None),
        ("certified_data_artifact.dataset", "other"),
        ("certified_data_artifact.sha256", "a" * 64),
        ("datasets", {"new_default": SimpleNamespace(sha256=None)}),
    ],
)
def test_refuse_a_mismatched_or_incomplete_bundle(us_bundle, field, value):
    from ssi_asset_limits.microcosm_run import certified_provenance

    parent, _, name = field.rpartition(".")
    setattr(getattr(us_bundle, parent) if parent else us_bundle, name, value)
    with pytest.raises(ValueError, match="bundle|certified"):
        certified_provenance()


def test_prepare_uses_the_default_dataset_name_and_digest(
    tmp_path, us_bundle, monkeypatch
):
    from ssi_asset_limits import microcosm_chunks, microcosm_run

    cached = tmp_path / "cached.h5"
    cached.write_bytes(b"tiny fixture")
    digest = microcosm_run.sha256_file(cached)
    us_bundle.datasets["new_default"].sha256 = digest
    us_bundle.certified_data_artifact.sha256 = digest

    def materialize(country, data_dir):
        assert country == "us"
        assert (data_dir / "new.h5").read_bytes() == b"tiny fixture"
        return SimpleNamespace(path=data_dir / "new.h5", source_uri="fixture")

    monkeypatch.setitem(
        sys.modules,
        "policyengine.provenance.dataset_materialization",
        SimpleNamespace(materialize_dataset=materialize),
    )
    monkeypatch.setattr(
        microcosm_chunks,
        "split_household_dataset",
        lambda *args: {"chunks": [{"path": str(cached)}]},
    )
    microcosm_run.prepare(tmp_path, 1, cached)
    manifest = json.loads((tmp_path / "chunk_manifest.json").read_text())
    assert manifest["source_sha256"] == digest
    cached.write_bytes(b"wrong default")
    with pytest.raises(ValueError, match="cached dataset sha256"):
        microcosm_run.prepare(tmp_path, 1, cached)


def test_resource_deeming_refused_only_when_native(monkeypatch, tmp_path):
    from ssi_asset_limits import microcosm_run

    engine = SimpleNamespace(variables={})
    monkeypatch.setitem(
        sys.modules, "policyengine_us.system", SimpleNamespace(system=engine)
    )
    microcosm_run._check_variant("resource_deeming")
    engine.variables["ssi_resources_deemed_from_ineligible_parent"] = object()
    microcosm_run._check_variant(None)
    with pytest.raises(
        ValueError, match="deeming is native.*without --variant"
    ):
        microcosm_run.run(tmp_path, 8_000, None, "resource_deeming")
    with pytest.raises(ValueError, match="deeming is native"):
        microcosm_run._variant_reform("resource_deeming")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "table", ["persons", "households", "persons_diagnostics"]
)
def test_resume_rejects_replaced_table_under_original_receipt(
    tmp_path, table, us_bundle
):
    from ssi_asset_limits.microcosm_run import _finished

    chunk = tmp_path / "chunk.h5"
    chunk.write_bytes(b"same certified population")
    scenario = "ten_twenty"
    destination = tmp_path / "chunk_0000" / scenario
    write_worker_tables(tmp_path, 0, scenario, run_frames())
    write_receipt(
        destination,
        chunk,
        scenario,
        us_bundle.bundle_id,
        us_bundle.source_sha256,
    )
    assert _finished(destination, chunk, scenario, us_bundle.bundle_id)
    path = destination / f"{table}.csv.gz"
    replacement = pd.read_csv(path)
    column = {
        "persons": "ssi_ten_twenty",
        "households": "snap_ten_twenty",
        "persons_diagnostics": "takes_up_ssi_if_eligible_ten_twenty",
    }[table]
    replacement.loc[0, column] = 3_456 if table != "persons_diagnostics" else 0
    replacement.to_csv(path, index=False)
    assert not _finished(destination, chunk, scenario, us_bundle.bundle_id)


def test_resume_rejects_legacy_or_truncated_markers(tmp_path, us_bundle):
    from ssi_asset_limits import microcosm_run as runner

    chunk = tmp_path / "chunk.h5"
    chunk.write_bytes(b"same certified population")
    scenario = "baseline"
    destination = tmp_path / "chunk_0000" / scenario
    write_worker_tables(tmp_path, 0, scenario, run_frames())
    receipt = write_receipt(
        destination,
        chunk,
        scenario,
        us_bundle.bundle_id,
        us_bundle.source_sha256,
    )
    marker = destination / "receipt.json"
    for missing in ("bundle_manifest_sha256", "output_sha256"):
        marker.write_text(
            json.dumps({k: v for k, v in receipt.items() if k != missing})
        )
        assert not runner._finished(
            destination, chunk, scenario, us_bundle.bundle_id
        )
    receipt["bundle_manifest_sha256"] = "0" * 64
    marker.write_text(json.dumps(receipt))
    assert not runner._finished(
        destination, chunk, scenario, us_bundle.bundle_id
    )

    manifest = tmp_path / "chunk_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "code_digest": code_digest(),
                "source_sha256": "a" * 64,
                "chunk_size": 1,
                "chunk_count": 1,
                "chunk_paths": [str(chunk)],
                "chunks": [{"path": str(chunk)}],
            }
        )
    )
    assert not runner._prepared(manifest, 1, "a" * 64)
    for path in (manifest, marker):
        path.write_text('{"partial":')
    assert not runner._prepared(manifest, 1, "a" * 64)
    assert not runner._finished(
        destination, chunk, scenario, us_bundle.bundle_id
    )


def test_one_process_per_scenario_per_batch_and_only_stale_workers_rerun(
    tmp_path, us_bundle, monkeypatch
):
    from ssi_asset_limits import microcosm_checks
    from ssi_asset_limits import microcosm_run as runner

    chunks = []
    for i in range(2):
        path = tmp_path / f"chunk_{i:04d}.h5"
        path.write_bytes(bytes([i]))
        chunks.append({"path": str(path), "sha256": runner.sha256_file(path)})
    manifest = {
        "code_digest": code_digest(),
        "source_sha256": us_bundle.datasets["new_default"].sha256,
        "chunk_size": 1,
        "chunk_count": 2,
        "chunk_paths": [c["path"] for c in chunks],
        "chunks": chunks,
    }
    (tmp_path / "chunk_manifest.json").write_text(json.dumps(manifest))
    launched = []

    def fake_process(command, lock_fd):
        assert "_worker" in command
        chunk = Path(command[command.index("--chunk") + 1])
        index = chunk.read_bytes()[0]
        scenario = command[command.index("--scenario") + 1]
        destination = Path(command[command.index("--out-dir") + 1])
        launched.append((index, scenario))
        frames = run_frames()
        for frame in frames:
            if "person_id" in frame:
                frame["person_id"] += index * 1000
            frame["household_id"] += index * 10
        write_worker_tables(tmp_path / "workers", index, scenario, frames)
        write_receipt(
            destination,
            chunk,
            scenario,
            us_bundle.bundle_id,
            us_bundle.source_sha256,
        )
        return 0

    monkeypatch.setattr(runner, "_run_in_group", fake_process)
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "fixture")
    monkeypatch.setattr(microcosm_checks, "write_checks", lambda *args: None)
    runner.run(tmp_path, 1, None)
    assert launched == [(i, s) for i in range(2) for s in SCENARIOS]
    readme = Path(__file__).parents[1] / "README.md"
    assert "one process per scenario per batch" in readme.read_text()
    marker = tmp_path / "run_metadata.json"
    metadata = json.loads(marker.read_text())
    assert runner.verified_bundle(metadata) == (
        us_bundle.bundle_id,
        us_bundle.source_sha256,
    )

    # Simulate an interruption before completion, with a single table from B.
    marker.unlink()
    table = tmp_path / "workers/chunk_0000/ten_twenty/persons.csv.gz"
    replacement = pd.read_csv(table)
    replacement.loc[0, "ssi_ten_twenty"] = 3_456
    replacement.to_csv(table, index=False)
    launched.clear()
    runner.run(tmp_path, 1, None)
    assert launched == [(0, "ten_twenty")]
    assembled = pd.read_csv(tmp_path / "persons.csv.gz")
    assert assembled.loc[0, "ssi_ten_twenty"] == 4_000
