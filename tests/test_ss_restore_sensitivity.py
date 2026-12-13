"""Exercise the restore workflow with synthetic tables and worker receipts."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from scripts import ss_restore_sensitivity as restore
from ssi_asset_limits.microcosm_run import SCENARIOS, sha256_file
from ssi_asset_limits.publish import check_sensitivity
from tests.test_microcosm_run import (
    provenance,
    run_frames,
    write_receipt,
    write_worker_tables,
)


@pytest.fixture
def rerun(tmp_path, monkeypatch):
    certified = tmp_path / "certified"
    certified.mkdir()
    for name, frame in zip(
        ("persons", "households", "persons_diagnostics"), run_frames()
    ):
        frame.to_csv(certified / f"{name}.csv.gz", index=False)
    source = certified / "source.h5"
    source.write_bytes(b"certified chunk")
    base = provenance()
    digest = "b" * 64
    metadata = {
        "provenance": base,
        "diagnostics": {
            "household_count": 1,
            "person_count": 2,
            "annualization": "fixture",
            "source_uri": "fixture",
            "source_sha256": base["dataset_sha256"],
            "bundle_manifest_sha256": digest,
            "chunk_count": 1,
            "chunk_paths": [str(source)],
            "chunks": [{"path": str(source), "sha256": sha256_file(source)}],
            "workers": [
                {
                    "scenario": s,
                    "bundle_id": base["bundle_id"],
                    "bundle_manifest_sha256": digest,
                }
                for s in SCENARIOS
            ],
        },
    }
    (certified / "run_metadata.json").write_text(json.dumps(metadata))
    out = tmp_path / "restored"
    candidate = out / restore.CANDIDATE
    candidate.parent.mkdir(parents=True)
    with pd.HDFStore(candidate, "w") as store:
        store.put("household", run_frames()[1])
    summary = {
        "sha256": sha256_file(candidate),
        "households": 1,
        "source_sha256": base["dataset_sha256"],
        "bundle_manifest_sha256": digest,
    }
    (out / "candidate.json").write_text(json.dumps(summary))
    for scenario in SCENARIOS:
        write_worker_tables(out, 0, scenario, run_frames())
    (out / "chunk_0000").rename(out / "workers")
    for scenario in SCENARIOS:
        write_receipt(
            out / "workers" / scenario,
            candidate,
            scenario,
            base["bundle_id"],
            digest,
        )
    release = SimpleNamespace(
        bundle_id=base["bundle_id"], source_sha256=digest
    )
    monkeypatch.setattr(restore, "_certified_release", lambda: release)
    monkeypatch.setattr(
        restore,
        "_run_scenario",
        lambda *args: pytest.fail("unexpected launch"),
    )
    monkeypatch.setattr(
        restore.sys, "argv", ["restore", str(certified), str(out)]
    )
    return certified, metadata, out


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("bundle_id", "us-6.27.1"),
        ("bundle_manifest_sha256", "c" * 64),
        ("chunk_sha256", "d" * 64),
        ("scenario", "baseline"),
        ("output_sha256", None),
    ],
)
def test_restore_refuses_mixed_receipts_before_splice_or_metadata(
    rerun, field, value
):
    certified, metadata, out = rerun
    # Same commit, population and inputs, with just one invalid receipt.
    path = out / "workers/ten_twenty/receipt.json"
    receipt = json.loads(path.read_text())
    receipt[field] = value
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="ten_twenty"):
        restore.main()
    assert not (out / "persons.csv.gz").exists()
    with pytest.raises(ValueError, match="ten_twenty"):
        restore.write_metadata(certified, metadata, out)
    assert not (out / "run_metadata.json").exists()


@pytest.mark.parametrize(
    "changed", ["candidate", "summary", "table", "source"]
)
def test_restore_verifies_bytes_before_reuse_and_splicing(rerun, changed):
    certified, metadata, out = rerun
    if changed == "candidate":
        (out / restore.CANDIDATE).write_bytes(b"other candidate")
    elif changed == "summary":
        (out / "candidate.json").unlink()
    elif changed == "table":
        (out / "workers/no_limit/persons.csv.gz").write_bytes(b"other output")
    else:
        path = out / "candidate.json"
        summary = json.loads(path.read_text())
        summary["source_sha256"] = "c" * 64
        path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="Candidate|worker"):
        restore.main()
    with pytest.raises(ValueError, match="Candidate|worker"):
        restore.splice(certified, metadata, out)
    assert not (out / "persons.csv.gz").exists()


def test_restore_refuses_wrong_installed_bundle(rerun, monkeypatch):
    other = SimpleNamespace(bundle_id="us-6.27.1", source_sha256="c" * 64)
    monkeypatch.setattr(restore, "_certified_release", lambda: other)
    with pytest.raises(ValueError, match="Installed bundle"):
        restore.main()


def test_restore_refuses_replaced_source_chunk(rerun):
    certified, _, out = rerun
    (out / restore.CANDIDATE).unlink()
    (certified / "source.h5").write_bytes(b"other source")
    with pytest.raises(ValueError, match="source chunks"):
        restore.main()


def test_restore_reuses_verified_workers_and_publishes(rerun):
    certified, metadata, out = rerun
    restore.main()
    restored = json.loads((out / "run_metadata.json").read_text())
    assert restored["provenance"]["bundle_id"] == "us-6.2.5"
    assert len(restored["diagnostics"]["workers"]) == 3
    check_sensitivity(
        pd.read_csv(out / "persons.csv.gz"),
        restored,
        pd.read_csv(certified / "persons.csv.gz"),
        metadata,
        out,
    )


def test_restore_checks_new_worker_before_splicing(rerun, monkeypatch):
    _, metadata, out = rerun
    candidate = out / restore.CANDIDATE
    contents = candidate.read_bytes()
    candidate.unlink()
    (out / "workers/no_limit/receipt.json").unlink()

    def rebuild(paths, destination):
        assert paths == metadata["diagnostics"]["chunk_paths"]
        assert not (out / "candidate.json").exists()
        destination.write_bytes(contents)
        return {"sha256": sha256_file(destination), "households": 1}

    def foreign_worker(chunk, scenario, destination):
        assert scenario == "no_limit"
        write_receipt(destination, chunk, scenario, "us-6.27.1", "d" * 64)

    monkeypatch.setattr(restore, "build_candidate", rebuild)
    monkeypatch.setattr(restore, "_run_scenario", foreign_worker)
    with pytest.raises(ValueError, match="no_limit"):
        restore.main()
    assert not (out / "persons.csv.gz").exists()
    assert not (out / "run_metadata.json").exists()
