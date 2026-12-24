"""Run preparation, worker I/O, assembly, checks and resume on a tiny HDF."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ssi_asset_limits import (
    microcosm_checks,
    microcosm_chunks,
    reform,
    run_receipt,
)
from ssi_asset_limits import microcosm_run as runner
from ssi_asset_limits.run_receipt import (
    LegacyRun,
    RunBusy,
    code_digest,
    open_run,
)
from ssi_asset_limits.strict_io import load_json
from tests.test_microcosm_chunks import synthetic_tables, write_source
from tests.test_microcosm_run import install_bundle

# The first pair gives G2 exactly 2%, the second G5 exactly 5%.
G2 = [10.00000000000013, 490.00000000000637]
G5 = [10.00000000000006, 190.00000000000114]


@pytest.fixture
def workflow(tmp_path, monkeypatch):
    tables = synthetic_tables()
    tables["/person"]["person_weight"] = [*G2, 7.0, *G5]
    tables["/household"]["household_weight"] = [*G2, 7.0]
    return build_workflow(tmp_path, monkeypatch, tables)


def build_workflow(tmp_path, monkeypatch, tables, scenario_values=None):
    """A runner over a tiny HDF with the engine replaced by table lookups.

    ``scenario_values`` maps a reform's (individual, couple) limits, or None
    for the baseline, to {(variable, entity): {id: value}} overrides.
    """
    out = tmp_path / "run"
    source = tmp_path / "source.h5"
    write_source(source, tables)
    release, _ = install_bundle(
        tmp_path, monkeypatch, "6.2.5", "2.2.1", "3.32.10", "1.0.0"
    )
    digest = runner.sha256_file(source)
    release.datasets[release.default_dataset].sha256 = digest
    release.certified_data_artifact.sha256 = digest
    local = SimpleNamespace(path=source, source_uri="fixture")
    monkeypatch.setitem(
        sys.modules,
        "policyengine.provenance.dataset_materialization",
        SimpleNamespace(materialize_dataset=lambda *a, **kw: local),
    )

    def inputs(dataset, **kwargs):
        with pd.HDFStore(dataset, "r") as store:
            people = store["person"].rename(
                columns={
                    "person_household_id": "household_id",
                    "person_marital_unit_id": "marital_unit_id",
                }
            )
            households = store["household"]
        return SimpleNamespace(
            populations={
                "person": SimpleNamespace(ids=people.person_id.to_numpy()),
                "household": SimpleNamespace(
                    ids=households.household_id.to_numpy()
                ),
            },
            tables={"person": people, "household": households},
            policyengine_bundle={"spm": {}},
            limits=getattr(kwargs.get("reform"), "limits", None),
        )

    def value(fixture, name, entity, *args):
        frame = fixture.tables[entity]
        overrides = (scenario_values or {}).get(fixture.limits, {})
        if (name, entity) in overrides:
            ids = frame[f"{entity}_id"]
            return ids.map(overrides[(name, entity)]).to_numpy(dtype=float)
        return frame[name].to_numpy() if name in frame else np.ones(len(frame))

    us = SimpleNamespace(managed_microsimulation=inputs)
    monkeypatch.setitem(sys.modules, "policyengine", SimpleNamespace(us=us))
    monkeypatch.setitem(
        sys.modules,
        "policyengine_us.system",
        SimpleNamespace(system=SimpleNamespace(variables={})),
    )
    monkeypatch.setattr(runner, "_calculate", value)
    monkeypatch.setattr(runner, "_variant_reform", lambda variant: object())
    monkeypatch.setattr(
        reform,
        "create_asset_limit_reform",
        lambda individual, couple, **kw: SimpleNamespace(
            limits=(individual, couple)
        ),
    )
    monkeypatch.setattr(
        runner.subprocess, "check_output", lambda *a, **kw: "fixture"
    )
    launched = []

    def admitted(args, lock_fd):
        if args[0] == "_prepare":
            runner.prepare(
                out, int(args[args.index("--chunk-size") + 1]), None
            )
            return
        assert args[0] == "_worker"
        chunk = Path(args[args.index("--chunk") + 1])
        scenario = args[args.index("--scenario") + 1]
        dest = Path(args[args.index("--out-dir") + 1])
        variant = args[-1] if "--variant" in args else None
        launched.append((chunk.name, scenario))
        runner.run_worker(chunk, scenario, dest, variant)

    monkeypatch.setattr(runner, "_admitted", admitted)
    return out, launched


@pytest.mark.parametrize("variant", [None, "resource_deeming"])
def test_run_seals_exact_worker_weights_and_all_tables(
    workflow, monkeypatch, variant
):
    out, _ = workflow
    write_checks = microcosm_checks.write_checks

    def checks(directory):
        assert (directory / "run_metadata.json").is_file()
        assert not (directory / "run_receipt.json").exists()
        write_checks(directory)

    monkeypatch.setattr(microcosm_checks, "write_checks", checks)
    runner.run(out, 3, None, variant)
    with open_run(out) as result:
        assert result.variant == variant
        diagnostics = result.metadata["diagnostics"]
        assert runner.chunks_match(diagnostics)
        assert all(
            worker["code_digest"] == result.receipt["code_digest"]
            and worker["variant"] == variant
            for worker in diagnostics["workers"]
        )
        persons = result.table("persons.csv.gz").sort_values("person_id")
        assert persons.person_weight.tolist() == [*G2, 7.0, *G5]
        households = result.table("households.csv.gz")
        assert households.household_weight.tolist() == [*G2, 7.0]
    households["household_net_income_ten_twenty"] += 100
    households.to_csv(out / "households.csv.gz", index=False)
    with (
        pytest.raises(ValueError, match="households.csv.gz differs"),
        open_run(out),
    ):
        pass


def test_second_run_is_busy_during_checks(workflow, monkeypatch):
    out, launched = workflow
    write_checks = microcosm_checks.write_checks

    def checks(directory):
        with pytest.raises(RunBusy):
            runner.run(directory, 3, None)
        write_checks(directory)

    monkeypatch.setattr(microcosm_checks, "write_checks", checks)
    runner.run(out, 3, None)
    assert len(launched) == len(runner.SCENARIOS)
    with pytest.raises(ValueError, match="completed run"):
        runner.run(out, 3, None)


def test_failed_checks_leave_legacy_run_unsealed(workflow, monkeypatch):
    out, _ = workflow

    def fail(directory):
        raise InterruptedError

    monkeypatch.setattr(microcosm_checks, "write_checks", fail)
    with pytest.raises(InterruptedError):
        runner.run(out, 3, None)
    with pytest.raises(ValueError, match="completed run"):
        runner.run(out, 3, None)
    with pytest.raises(LegacyRun), open_run(out):
        pass


def test_assembly_refuses_worker_replaced_after_finished(
    workflow, monkeypatch
):
    out, _ = workflow
    finished = runner._finished

    def swap(destination, *args, **kwargs):
        receipt = finished(destination, *args, **kwargs)
        if receipt and receipt["scenario"] == "ten_twenty":
            path = destination / "persons.csv.gz"
            (destination / "receipt.json").unlink()
            path.write_bytes(b"interrupted rerun")
        return receipt

    monkeypatch.setattr(runner, "_finished", swap)
    with pytest.raises(ValueError, match="differs from the worker receipt"):
        runner.run(out, 3, None)
    assert not (out / "run_metadata.json").exists()
    assert not (out / "run_receipt.json").exists()


def test_assembly_refuses_revision_change_between_workers(
    workflow, monkeypatch
):
    out, _ = workflow
    finished = runner._finished

    def change_code(destination, *args, **kwargs):
        receipt = finished(destination, *args, **kwargs)
        if receipt and receipt["scenario"] == "baseline":
            monkeypatch.setattr(runner, "code_digest", lambda: "f" * 64)
        return receipt

    monkeypatch.setattr(runner, "_finished", change_code)
    with pytest.raises(ValueError, match="different code"):
        runner.run(out, 3, None)
    assert not (out / "run_metadata.json").exists()
    assert not (out / "run_receipt.json").exists()


def interrupt_before_assembly(workflow, monkeypatch, size):
    out, launched = workflow

    def interrupt(*args):
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(runner, "assemble_run", interrupt)
        with pytest.raises(InterruptedError):
            runner.run(out, size, None)
    launched.clear()
    return out, launched


def test_chunks_from_older_splitting_code_are_not_reused(
    workflow, monkeypatch
):
    """The old splitter wrote age 99 for everyone before the interruption."""
    split = microcosm_chunks.split_household_dataset

    def old_split(*args):
        manifest = split(*args)
        for path in manifest["chunk_paths"]:
            with pd.HDFStore(path, "a") as store:
                people = store["person"]
                people["age"] = 99
                store.put("person", people, format="fixed")
        return manifest

    with monkeypatch.context() as old:
        old.setattr(microcosm_chunks, "split_household_dataset", old_split)
        for module in (runner, run_receipt):
            old.setattr(module, "code_digest", lambda: "0" * 64)
        out, _ = interrupt_before_assembly(workflow, old, 3)

    runner.run(out, 3, None)
    with open_run(out) as result:
        assert result.receipt["code_digest"] == code_digest()
        assert 99 not in result.table("persons.csv.gz").age.tolist()


@pytest.mark.parametrize("missing_digest", [True, False])
def test_resume_only_prepares_unverified_chunks(
    workflow, monkeypatch, missing_digest
):
    out, launched = interrupt_before_assembly(workflow, monkeypatch, 3)
    path = out / "chunk_manifest.json"
    manifest = load_json(path)
    chunk = Path(manifest["chunk_paths"][0])
    original = chunk.stat()
    if missing_digest:
        manifest.pop("code_digest", None)
        runner.write_marker(path, manifest)

    prepared = []
    prepare = runner.prepare

    def record(*args):
        prepared.append(args[0])
        prepare(*args)

    monkeypatch.setattr(runner, "prepare", record)
    runner.run(out, 3, None)
    assert prepared == ([out] if missing_digest else [])
    assert launched == []
    assert chunk.stat().st_mtime_ns == original.st_mtime_ns
    assert load_json(path)["code_digest"] == code_digest()


@pytest.mark.parametrize("stale", ["code_digest", "missing_digest", "chunk"])
def test_resume_reruns_only_worker_with_stale_identity(
    workflow, monkeypatch, stale
):
    out, launched = interrupt_before_assembly(workflow, monkeypatch, 3)
    marker = out / "workers/chunk_0000/baseline/receipt.json"
    receipt = load_json(marker)
    if stale == "missing_digest":
        del receipt["code_digest"]
    elif stale == "chunk":
        receipt["chunk"] = str(out / "previous/chunk_0000.h5")
    else:
        receipt["code_digest"] = "f" * 64
    runner.write_marker(marker, receipt)
    runner.run(out, 3, None)
    assert launched == [("chunk_0000.h5", "baseline")]
    with open_run(out) as result:
        worker = result.metadata["diagnostics"]["workers"][0]
        assert worker["code_digest"] == code_digest()
        assert worker["chunk"] == str(result.chunk_paths[0])


def test_repair_reuses_workers_for_undamaged_chunk(workflow, monkeypatch):
    out, launched = interrupt_before_assembly(workflow, monkeypatch, 2)
    manifest = load_json(out / "chunk_manifest.json")
    good, bad = map(Path, manifest["chunk_paths"])
    original = good.stat()
    bad.write_bytes(b"broken HDF")
    runner.run(out, 2, None)
    assert good.stat().st_mtime_ns == original.st_mtime_ns
    with open_run(out) as result:
        assert runner.chunks_match(result.metadata["diagnostics"])
        assert len(result.table("persons.csv.gz")) == 5
        repaired = result.receipt["chunks"]
        assert repaired[0]["sha256"] == manifest["chunks"][0]["sha256"]
        # A repair that reproduces the original bytes can reuse both batches.
        changed = repaired[1]["sha256"] != manifest["chunks"][1]["sha256"]
        expected = [(bad.name, scenario) for scenario in runner.SCENARIOS]
        assert launched == (expected if changed else [])
