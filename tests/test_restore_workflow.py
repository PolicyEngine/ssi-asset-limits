"""Splice a synthetic household into a receipted two-household run."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from scripts import ss_restore_sensitivity as restore
from ssi_asset_limits import microcosm_run as runner
from ssi_asset_limits import run_receipt
from ssi_asset_limits.microcosm_chunks import NESTED_ENTITIES
from ssi_asset_limits.publish import sensitivity
from ssi_asset_limits.strict_io import read_csv
from tests.test_microcosm_chunks import write_source
from tests.test_microcosm_run import (
    provenance,
    run_frames,
    write_receipt,
    write_worker_tables,
)
from tests.test_publish import toy_frames, write_metadata, write_run

WEIGHTS = [10.00000000000013, 490.00000000000637]


def _setup(tmp_path, monkeypatch, prefix="person_", affected=True):
    certified, out = tmp_path / "certified", tmp_path / "restored"
    certified.mkdir()
    base = provenance()
    release = SimpleNamespace(
        bundle_id=base["bundle_id"], source_sha256="b" * 64
    )
    persons, households, diagnostics = run_frames()
    households = pd.concat([households, households], ignore_index=True)
    households["household_id"] = [10, 20]
    households["household_weight"] = persons["person_weight"] = WEIGHTS
    persons["household_id"] = diagnostics["household_id"] = [10, 20]
    frames = persons, households, diagnostics
    for name, frame in zip(runner.WORKER_TABLES, frames, strict=True):
        frame.to_csv(certified / f"{name}.csv.gz", index=False)

    people = persons[["person_id", "age", "person_weight"]].copy()
    people[f"{prefix}household_id"] = persons["household_id"]
    people["SS_VAL"] = [1200 if affected else 0, 0]
    people[restore.COMPONENTS] = 0
    tables = {
        "/person": people,
        "/household": households[["household_id", "household_weight"]],
        "/_time_period": pd.Series([2024]),
    }
    for entity in NESTED_ENTITIES:
        people[f"{prefix}{entity}_id"] = [1, 2]
        tables[f"/{entity}"] = pd.DataFrame({f"{entity}_id": [1, 2]})
    chunk = certified / "chunk.h5"
    write_source(chunk, tables)
    workers = certified / "workers"
    receipts = []
    for scenario in runner.SCENARIOS:
        write_worker_tables(workers, 0, scenario, frames)
        receipts.append(
            write_receipt(
                workers / "chunk_0000" / scenario,
                chunk,
                scenario,
                release.bundle_id,
                release.source_sha256,
            )
        )
    with run_receipt.run_lock(certified, exclusive=True):
        runner.write_run_metadata(
            certified,
            base,
            {
                "household_count": 2,
                "person_count": 2,
                "annualization": "fixture",
                "source_uri": "fixture",
                "source_sha256": base["dataset_sha256"],
                "bundle_manifest_sha256": release.source_sha256,
                "chunk_count": 1,
                "chunk_paths": [str(chunk)],
                "chunks": [
                    {"path": str(chunk), "sha256": runner.sha256_file(chunk)}
                ],
                "workers": receipts,
            },
        )
        run_receipt.write_receipt(certified)

    def worker(candidate, scenario, destination, lock_fd):
        with (
            pytest.raises(run_receipt.RunBusy),
            run_receipt.run_lock(out, exclusive=True),
        ):
            pass
        repaired = [frame.iloc[:1].copy() for frame in frames]
        repaired[0]["ssi_ten_twenty"] = 3000
        write_worker_tables(destination.parent, 0, scenario, repaired)
        destination.mkdir(exist_ok=True)
        for table in (destination.parent / "chunk_0000" / scenario).iterdir():
            table.replace(destination / table.name)
        write_receipt(
            destination,
            candidate,
            scenario,
            release.bundle_id,
            release.source_sha256,
        )

    monkeypatch.setattr(restore, "_run_scenario", worker)
    monkeypatch.setattr(restore, "_certified_release", lambda: release)
    monkeypatch.setattr(
        restore.sys, "argv", ["restore", str(certified), str(out)]
    )
    return chunk, out


@pytest.mark.parametrize("prefix", ["person_", ""], ids=["legacy", "modern"])
def test_restore_seals_splice_for_both_foreign_key_spellings(
    tmp_path, monkeypatch, prefix
):
    chunk, out = _setup(tmp_path, monkeypatch, prefix)
    # As in the README, use relative paths and reopen from a different cwd.
    with monkeypatch.context() as cli:
        cli.chdir(tmp_path)
        cli.setattr(restore.sys, "argv", ["restore", "certified", "restored"])
        restore.main()
    candidate = out / restore.CANDIDATE
    with run_receipt.open_run(out) as run:
        assert run.variant == run_receipt.RESTORE
        assert run.chunk_paths == [chunk, candidate]
        with pd.HDFStore(candidate, "r") as store:
            repaired = store["person"]
            assert repaired.social_security_retirement.tolist() == [1200]
            for entity in NESTED_ENTITIES:
                assert store[entity][f"{entity}_id"].tolist() == [1]
        persons = run.table("persons.csv.gz").sort_values("person_id")
        assert persons.person_id.tolist() == [101, 102]
        assert persons.person_weight.tolist() == WEIGHTS
        assert persons.ssi_ten_twenty.tolist() == [3000, 6000]
    persons["ssi_ten_twenty"] = persons.ssi_baseline
    persons.to_csv(out / "persons.csv.gz", index=False)
    with (
        pytest.raises(ValueError, match="persons.csv.gz differs"),
        run_receipt.open_run(out),
    ):
        pass


def test_restore_rejects_worker_swap_after_verification(tmp_path, monkeypatch):
    _, out = _setup(tmp_path, monkeypatch)
    finished = restore._finished

    def swap(destination, *args, **kwargs):
        receipt = finished(destination, *args, **kwargs)
        if receipt and receipt["scenario"] == "ten_twenty":
            path = destination / "persons.csv.gz"
            replacement = read_csv(path)
            replacement["ssi_ten_twenty"] = 0
            replacement.to_csv(path, index=False)
        return receipt

    monkeypatch.setattr(restore, "_finished", swap)
    with pytest.raises(ValueError, match="differs from the worker receipt"):
        restore.main()
    assert not (out / "persons.csv.gz").exists()
    assert not (out / "run_receipt.json").exists()


def _interrupt(*args, **kwargs):
    raise InterruptedError


def test_repaired_file_from_older_script_is_not_reused(tmp_path, monkeypatch):
    """An older script doubled benefits and stopped after its workers ran."""
    _, out = _setup(tmp_path, monkeypatch)
    source = Path(restore.__file__).read_text()
    marker = "    return person\n"
    assert source.count(marker) == 1
    older = tmp_path / "ss_restore_sensitivity.py"
    older.write_text(
        source.replace(
            marker,
            f'    person["social_security_retirement"] *= 2\n{marker}',
        )
    )
    spec = importlib.util.spec_from_file_location("older_restore", older)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    old._certified_release = restore._certified_release
    old._run_scenario = restore._run_scenario
    old._splice_tables = _interrupt
    with pytest.raises(InterruptedError):
        old.main()
    candidate = out / restore.CANDIDATE
    wrong = pd.read_hdf(candidate, "person")
    assert wrong.social_security_retirement.tolist() == [2400]

    worker = Mock(wraps=restore._run_scenario)
    with monkeypatch.context() as resumed:
        resumed.setattr(restore, "_run_scenario", worker)
        resumed.setattr(restore, "_splice_tables", _interrupt)
        with pytest.raises(InterruptedError):
            restore.main()
    repaired = pd.read_hdf(candidate, "person")
    assert repaired.social_security_retirement.tolist() == [1200]
    launched = [call.args[1] for call in worker.call_args_list]
    assert launched == list(runner.SCENARIOS)

    # A second resume on unchanged code needs neither rebuild nor workers.
    monkeypatch.setattr(restore, "build_candidate", _interrupt)
    monkeypatch.setattr(restore, "_run_scenario", _interrupt)
    restore.main()
    marker = json.loads((out / "candidate.json").read_text())
    assert marker["code_digest"] == run_receipt.code_digest()
    assert marker["script_sha256"] == runner.sha256_file(
        Path(restore.__file__)
    )
    with run_receipt.open_run(out) as run:
        assert run.variant == run_receipt.RESTORE
        assert run.metadata["diagnostics"]["candidate"] == marker


@pytest.mark.parametrize(
    "change", ["no_marker", "no_package", "no_script", "other_package"]
)
def test_restore_rebuilds_unverified_candidate(tmp_path, monkeypatch, change):
    _, out = _setup(tmp_path, monkeypatch)
    with monkeypatch.context() as first:
        first.setattr(restore, "_run_scenario", _interrupt)
        with pytest.raises(InterruptedError):
            restore.main()

    candidate = out / restore.CANDIDATE
    with pd.HDFStore(candidate, "a") as store:
        wrong = store["person"]
        wrong["social_security_retirement"] *= 2
        store.put("person", wrong, format="fixed")
    marker = out / "candidate.json"
    if change == "no_marker":
        marker.unlink()
    else:
        summary = json.loads(marker.read_text())
        summary["sha256"] = runner.sha256_file(candidate)
        if change == "no_package":
            summary.pop("code_digest", None)
        elif change == "no_script":
            summary.pop("script_sha256", None)
        else:
            summary["code_digest"] = "0" * 64
        runner.write_marker(marker, summary)
    restore.main()
    repaired = pd.read_hdf(candidate, "person")
    assert repaired.social_security_retirement.tolist() == [1200]


def test_interrupted_repair_never_exposes_partial_file(tmp_path, monkeypatch):
    _, out = _setup(tmp_path, monkeypatch)

    def interrupt_build(paths, destination):
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"partial")
        raise InterruptedError

    monkeypatch.setattr(restore, "build_candidate", interrupt_build)
    with pytest.raises(InterruptedError):
        restore.main()
    assert not (out / restore.CANDIDATE).exists()
    assert not (out / "candidate.json").exists()


@pytest.mark.parametrize("field", ["code_digest", "script_sha256"])
def test_publisher_refuses_repair_from_other_code(tmp_path, field):
    persons, households = toy_frames()
    base = write_run(tmp_path / "certified", persons, households)
    out = tmp_path / "restored"
    metadata = write_run(out, persons, households, run_receipt.RESTORE)
    metadata["diagnostics"]["candidate"][field] = "0" * 64
    write_metadata(out, metadata)
    with pytest.raises(ValueError, match="(?i)candidate|repaired|restoration"):
        sensitivity(out, persons, base)


def test_restore_omits_empty_sensitivity_on_retry(
    tmp_path, monkeypatch, capsys
):
    _, out = _setup(tmp_path, monkeypatch, affected=False)
    for _ in range(2):
        restore.main()
        assert "household" in capsys.readouterr().out.lower()
        for name in (
            restore.CANDIDATE,
            "candidate.json",
            "run_metadata.json",
            "run_receipt.json",
        ):
            assert not (out / name).exists()
