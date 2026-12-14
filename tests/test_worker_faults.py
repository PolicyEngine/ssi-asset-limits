"""Faults the runner can reach on its own must stop the run.

A worker left running by a killed coordinator can write into the folder a
rerun's worker is using, and an engine can return fewer people than its
chunk holds. Neither may reach the assembled run, the gate or the published
sensitivity.
"""

import io
import sys

import pandas as pd
import pytest

from scripts import ss_restore_sensitivity as restore
from ssi_asset_limits import microcosm_run as runner
from ssi_asset_limits.run_receipt import open_run
from tests.test_end_to_end import sealed_run


def committed(monkeypatch):
    monkeypatch.setattr(
        runner,
        "code_state",
        lambda: {"code_commit": "fixture", "code_dirty": False},
    )


def engine_people(monkeypatch, edit):
    """An engine whose person table is ``edit`` of the chunk's."""
    engine = sys.modules["policyengine"].us
    load = engine.managed_microsimulation

    def edited(*args, **kwargs):
        simulation = load(*args, **kwargs)
        people = edit(simulation.tables["person"])
        simulation.tables["person"] = people
        simulation.populations["person"].ids = people.person_id.to_numpy()
        return simulation

    monkeypatch.setattr(engine, "managed_microsimulation", edited)


def without_person(monkeypatch, person_id):
    engine_people(
        monkeypatch, lambda people: people[people.person_id != person_id]
    )


def test_leftover_worker_write_stops_the_run(tmp_path, monkeypatch):
    write = runner.write_bytes

    def leftover(path, data):
        write(path, data)
        if path.name == "persons.csv.gz" and path.parent.name == "ten_twenty":
            # Another worker finishes into the same folder with other values.
            other = pd.read_csv(io.BytesIO(data), compression="gzip")
            other["ssi_ten_twenty"] = 0.0
            path.write_bytes(runner.csv_gz_bytes(other))

    monkeypatch.setattr(runner, "write_bytes", leftover)
    with pytest.raises(ValueError, match="Worker failed verification"):
        sealed_run(tmp_path, monkeypatch, 10.0)
    assert not (tmp_path / "run" / runner.METADATA_FILE).exists()


def test_engine_missing_a_person_stops_the_run(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="person_id values differ"):
        sealed_run(
            tmp_path,
            monkeypatch,
            10.0,
            before_run=lambda: without_person(monkeypatch, 41),
        )
    assert not (tmp_path / "run" / runner.METADATA_FILE).exists()


def test_engine_repeating_a_person_stops_the_run(tmp_path, monkeypatch):
    def repeat(people):
        return pd.concat([people, people[people.person_id == 45]])

    with pytest.raises(ValueError, match="person_id values differ"):
        sealed_run(
            tmp_path,
            monkeypatch,
            10.0,
            before_run=lambda: engine_people(monkeypatch, repeat),
        )


def restoration(tmp_path, monkeypatch, missing=None):
    committed(monkeypatch)
    (tmp_path / "base").mkdir()
    base = sealed_run(tmp_path / "base", monkeypatch, 10.0)
    monkeypatch.setattr(restore, "_run_scenario", runner.run_worker)
    if missing is not None:
        without_person(monkeypatch, missing)
    restored = tmp_path / "restored"
    restore.splice(base, restored, run_missing=True)
    return restored


def test_restoration_control_splices_every_candidate(tmp_path, monkeypatch):
    restored = restoration(tmp_path, monkeypatch)
    with open_run(restored) as run:
        ids = set(run.table("persons.csv.gz").person_id)
    assert {41, 45} <= ids


def test_restoration_engine_missing_a_person_is_refused(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="person_id values differ"):
        restoration(tmp_path, monkeypatch, missing=41)
    assert not (tmp_path / "restored" / runner.METADATA_FILE).exists()
