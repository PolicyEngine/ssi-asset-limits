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
from ssi_asset_limits import gate
from ssi_asset_limits import microcosm_run as runner
from ssi_asset_limits.run_receipt import open_run, write_receipt
from ssi_asset_limits.strict_io import load_json
from tests.test_end_to_end import sealed_run
from tests.test_microcosm_chunks import synthetic_tables
from tests.test_runner_workflow import build_workflow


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


@pytest.mark.parametrize("digest", [None, "0" * 64], ids=["missing", "wrong"])
def test_gate_refuses_unverified_preparation(tmp_path, monkeypatch, digest):
    out = sealed_run(tmp_path, monkeypatch, 10.0)
    path = out / runner.METADATA_FILE
    metadata = load_json(path)
    diagnostics = metadata["diagnostics"]
    if digest is None:
        diagnostics.pop("code_digest", None)
    else:
        diagnostics["code_digest"] = digest
    runner.write_marker(path, metadata)
    write_receipt(out)
    report = gate.evaluate_gate(out)
    assert not report["passed"]
    assert "code_digest" in report["note"]
    assert report["items"]["G1"]["status"] == "unknown"


def engine_chunk(tmp_path, monkeypatch, *, inherited=False):
    """One worker with editable engine results and unchanged HDF inputs."""
    tables = synthetic_tables()
    tables["/household"].loc[
        lambda h: h.household_id == 10, "household_weight"
    ] = 0
    people = tables["/person"]
    if inherited:
        people.drop(columns="person_weight", inplace=True)
        people.rename(
            columns={
                "person_household_id": "household_id",
                "person_marital_unit_id": "marital_unit_id",
            },
            inplace=True,
        )
    else:
        people.loc[people.person_id == 102, "person_weight"] = 0
    build_workflow(tmp_path, monkeypatch, tables)
    chunk = tmp_path / "source.h5"
    engine = sys.modules["policyengine"].us
    simulation = engine.managed_microsimulation(chunk)
    monkeypatch.setattr(
        engine, "managed_microsimulation", lambda **kw: simulation
    )
    results = simulation.tables
    if inherited:
        results["person"]["person_weight"] = [2.0, 2.0, 0.0, 1.25, 1.25]
    for entity, frame in results.items():
        frame[f"{entity}_weight"] *= 1.0164922

    def run():
        for entity, frame in results.items():
            simulation.populations[entity].ids = frame[
                f"{entity}_id"
            ].to_numpy()
        runner.run_worker(chunk, "baseline", tmp_path / "worker")

    return results, run


@pytest.mark.parametrize("damage", ["missing", "repeated"])
def test_engine_household_ids_must_match(tmp_path, monkeypatch, damage):
    results, run = engine_chunk(tmp_path, monkeypatch)
    households = results["household"]
    if damage == "missing":
        results["household"] = households.iloc[1:]
    else:
        results["household"] = pd.concat([households, households.iloc[:1]])
    with pytest.raises(ValueError, match="household_id values differ"):
        run()


@pytest.mark.parametrize(
    ("entity", "column", "wrong"),
    [
        ("person", "household_id", 90),
        ("person", "marital_unit_id", 81),
        ("person", "age", 999),
        ("person", "person_weight", 2.0),
        ("household", "household_weight", 1.25),
    ],
)
def test_engine_cannot_change_chunk_input(
    tmp_path, monkeypatch, entity, column, wrong
):
    results, run = engine_chunk(tmp_path, monkeypatch)
    frame = results[entity]
    frame.loc[frame.index[0], column] = wrong
    with pytest.raises(ValueError, match=column):
        run()


@pytest.mark.parametrize("entity", ["person", "household"])
def test_engine_zero_weight_stays_zero(tmp_path, monkeypatch, entity):
    results, run = engine_chunk(tmp_path, monkeypatch)
    frame = results[entity]
    column = f"{entity}_weight"
    frame.loc[frame[column] == 0, column] = 1e-12
    with pytest.raises(ValueError, match=column):
        run()


@pytest.mark.parametrize("inherited", [False, True])
def test_engine_accepts_reordered_rows_and_uprating(
    tmp_path, monkeypatch, inherited
):
    results, run = engine_chunk(tmp_path, monkeypatch, inherited=inherited)
    for entity, frame in results.items():
        # Small rounding differences in the Census factor are expected.
        frame.loc[frame.index[0], f"{entity}_weight"] *= 1 + 2.2e-7
        results[entity] = frame.iloc[::-1]
    run()


def restoration(tmp_path, monkeypatch, missing=None):
    committed(monkeypatch)
    (tmp_path / "base").mkdir()
    base = sealed_run(tmp_path / "base", monkeypatch, 10.0)

    def worker(candidate, scenario, destination, lock_fd):
        runner.run_worker(candidate, scenario, destination)

    monkeypatch.setattr(restore, "_run_scenario", worker)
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
