"""Exercise interrupted writes without loading the simulation engine."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from ssi_asset_limits import microcosm_chunks
from ssi_asset_limits import microcosm_run as runner
from ssi_asset_limits.run_receipt import code_digest


@pytest.fixture
def published(monkeypatch):
    """Observe each complete marker at the moment of its atomic rename."""
    markers = {}
    replace = Path.replace

    def observe(source, target):
        target = Path(target)
        if target.name in {"receipt.json", "chunk_manifest.json"}:
            assert source.parent == target.parent
            assert not target.exists()
            markers[target] = json.loads(source.read_text())
        return replace(source, target)

    monkeypatch.setattr(Path, "replace", observe)
    return markers


def test_worker_invalidates_receipt_then_atomically_records_hashes(
    tmp_path, monkeypatch, published
):
    chunk = tmp_path / "chunk.h5"
    with pd.HDFStore(chunk, "w") as store:
        store.put(
            "person",
            pd.DataFrame(
                {
                    "person_id": [1],
                    "household_id": [1],
                    "marital_unit_id": [1],
                    "age": [1],
                }
            ),
        )
        store.put(
            "household",
            pd.DataFrame({"household_id": [1], "household_weight": [1]}),
        )
    marker = tmp_path / "receipt.json"
    marker.write_text('{"bundle_id": "us-6.2.5"}')
    (tmp_path / "persons.csv.gz").write_bytes(b"previous results")
    release = SimpleNamespace(bundle_id="us-6.27.1", source_sha256="a" * 64)
    population = SimpleNamespace(ids=[1])
    fake = SimpleNamespace(
        populations={"person": population, "household": population},
        policyengine_bundle={"spm": {}},
    )
    us = SimpleNamespace(managed_microsimulation=lambda **kwargs: fake)
    monkeypatch.setitem(sys.modules, "policyengine", SimpleNamespace(us=us))
    monkeypatch.setattr(runner, "_certified_release", lambda: release)
    monkeypatch.setattr(runner, "_calculate", lambda *args: [1])
    monkeypatch.setattr(runner, "code_state", lambda: {})
    to_csv = pd.DataFrame.to_csv

    def interrupt(frame, path, **kwargs):
        assert not marker.exists()
        to_csv(frame, path, **kwargs)
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(pd.DataFrame, "to_csv", interrupt)
        with pytest.raises(InterruptedError):
            runner.run_worker(chunk, "baseline", tmp_path)
    assert not marker.exists()
    runner.run_worker(chunk, "baseline", tmp_path)
    receipt = json.loads(marker.read_text())
    assert receipt == published[marker]
    assert receipt["bundle_manifest_sha256"] == release.source_sha256
    assert receipt["code_digest"] == code_digest()
    assert receipt["chunk"] == str(chunk)
    assert receipt["chunk_sha256"] == runner.sha256_file(chunk)
    assert receipt["output_sha256"] == {
        f"{name}.csv.gz": runner.sha256_file(tmp_path / f"{name}.csv.gz")
        for name in ("persons", "households", "persons_diagnostics")
    }


def test_prepare_invalidates_then_atomically_records_chunk_hashes(
    tmp_path, monkeypatch, published
):
    source = tmp_path / "source.h5"
    source.write_bytes(b"certified data")
    dataset = SimpleNamespace(sha256=runner.sha256_file(source))
    release = SimpleNamespace(
        default_dataset="test", datasets={"test": dataset}
    )
    monkeypatch.setattr(runner, "_certified_release", lambda: release)
    materialized = SimpleNamespace(path=source, source_uri="fixture")
    monkeypatch.setitem(
        sys.modules,
        "policyengine.provenance.dataset_materialization",
        SimpleNamespace(
            materialize_dataset=lambda country, data_dir: materialized
        ),
    )
    marker = tmp_path / "chunk_manifest.json"
    chunk = tmp_path / "chunk_0000.h5"
    chunk.write_bytes(b"old chunk")
    marker.write_text(json.dumps({"chunk_paths": [str(chunk)]}))
    interrupted = True

    def split(*args):
        assert not marker.exists()
        chunk.write_bytes(b"new chunk")
        if interrupted:
            raise InterruptedError
        return {
            "chunk_count": 1,
            "chunk_size": 1,
            "chunk_paths": [str(chunk)],
            "chunks": [{"path": str(chunk)}],
        }

    monkeypatch.setattr(microcosm_chunks, "split_household_dataset", split)
    with pytest.raises(InterruptedError):
        runner.prepare(tmp_path, 1, None)
    assert not marker.exists()
    interrupted = False
    runner.prepare(tmp_path, 1, None)
    manifest = json.loads(marker.read_text())
    assert manifest == published[marker]
    assert manifest["chunks"][0]["sha256"] == runner.sha256_file(chunk)
