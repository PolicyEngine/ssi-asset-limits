import json
import os
import signal
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from ssi_asset_limits import run_receipt
from ssi_asset_limits.microcosm_run import run_writer
from ssi_asset_limits.run_receipt import (
    LegacyRun,
    RunBusy,
    code_digest,
    open_run,
    run_lock,
    write_receipt,
)


def _run(tmp_path, variant=None):
    run = tmp_path / "run"
    chunks = run / "chunks" / "population"
    chunks.mkdir(parents=True)
    paths = []
    for index in range(2):
        path = chunks / f"chunk_{index:04d}.h5"
        path.write_bytes(f"chunk {index}".encode())
        paths.append(str(path))
    for name in run_receipt.TABLES:
        pd.DataFrame({"person_id": [1, 2], "w": [0.1, 0.2]}).to_csv(
            run / name, index=False
        )
    diagnostics = {"variant": variant, "chunk_paths": paths}
    if variant == run_receipt.RESTORE:
        repaired = run / "chunks" / "candidate.h5"
        repaired.write_bytes(b"repaired")
        diagnostics = {
            "variant": variant,
            "certified_chunk_paths": paths,
            "repaired_chunk": str(repaired),
            "candidate": {"households": 1},
        }
    (run / "run_metadata.json").write_text(
        json.dumps({"provenance": {}, "diagnostics": diagnostics})
    )
    return run


@pytest.mark.parametrize(
    "variant", [None, "resource_deeming", "restore_cps_social_security"]
)
def test_a_receipted_run_opens_with_its_bytes(tmp_path, variant):
    run = _run(tmp_path, variant)
    with run_lock(run, exclusive=True):
        receipt = write_receipt(run)
    assert receipt["variant"] == variant
    with open_run(run) as verified:
        assert verified.variant == variant
        assert verified.table("persons.csv.gz")["w"].tolist() == [0.1, 0.2]
        assert len(verified.chunk_paths) == (3 if variant else 2) - (
            variant == "resource_deeming"
        )


def test_no_receipt_is_a_legacy_run(tmp_path):
    with pytest.raises(LegacyRun), open_run(_run(tmp_path)):
        pass


@pytest.mark.parametrize("name", [*run_receipt.FILES])
def test_any_changed_file_is_refused(tmp_path, name):
    run = _run(tmp_path)
    write_receipt(run)
    path = run / name
    if name == "run_metadata.json":
        path.write_bytes(path.read_bytes() + b" ")
    else:
        pd.DataFrame({"person_id": [1, 2], "w": [0.1, 0.3]}).to_csv(
            path, index=False
        )
    with pytest.raises(ValueError, match="differs from the run receipt"):
        with open_run(run):
            pass


def test_a_changed_or_missing_chunk_is_refused(tmp_path):
    run = _run(tmp_path)
    write_receipt(run)
    chunk = run / "chunks" / "population" / "chunk_0001.h5"
    chunk.write_bytes(b"other")
    with pytest.raises(ValueError, match="differs"), open_run(run):
        pass
    chunk.unlink()
    with pytest.raises(ValueError, match="missing"), open_run(run):
        pass


def test_chunks_must_match_the_metadata(tmp_path):
    run = _run(tmp_path)
    write_receipt(run)
    path = run / "run_receipt.json"
    receipt = json.loads(path.read_text())
    receipt["chunks"] = receipt["chunks"][:1]
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="chunks differ"), open_run(run):
        pass


def test_variant_structure_is_enforced(tmp_path):
    run = _run(tmp_path, "resource_deeming")
    metadata = json.loads((run / "run_metadata.json").read_text())
    metadata["diagnostics"]["candidate"] = {"households": 1}
    (run / "run_metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="splice fields"):
        write_receipt(run)


def test_receipt_and_metadata_must_agree_on_variant(tmp_path):
    run = _run(tmp_path)
    write_receipt(run)
    path = run / "run_receipt.json"
    receipt = json.loads(path.read_text())
    receipt["variant"] = "resource_deeming"
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="disagree on variant"):
        with open_run(run):
            pass


def test_duplicate_keys_in_the_receipt_are_refused(tmp_path):
    run = _run(tmp_path)
    write_receipt(run)
    path = run / "run_receipt.json"
    text = path.read_text().replace(
        '"variant": null', '"variant": "resource_deeming", "variant": null'
    )
    path.write_text(text)
    with pytest.raises(ValueError, match="duplicate JSON key"):
        with open_run(run):
            pass


def test_a_writer_excludes_readers_and_other_writers(tmp_path):
    run = _run(tmp_path)
    write_receipt(run)
    with run_lock(run, exclusive=True):
        with pytest.raises(RunBusy), open_run(run):
            pass
        with pytest.raises(RunBusy), run_lock(run, exclusive=True):
            pass
    with open_run(run), open_run(run):
        with pytest.raises(RunBusy), run_lock(run, exclusive=True):
            pass


def test_shared_lock_on_legacy_run_excludes_first_writer(tmp_path):
    run = _run(tmp_path)
    with run_lock(run, exclusive=False), run_lock(run, exclusive=False):
        with pytest.raises(RunBusy), run_lock(run, exclusive=True):
            pass
    assert not (run / run_receipt.LOCK_FILE).exists()
    with run_lock(run, exclusive=True):
        assert (run / run_receipt.LOCK_FILE).is_file()


def _coordinate():
    """Run the real launch path in a disposable process, with no engine."""
    from scripts import ss_restore_sensitivity as restore
    from ssi_asset_limits import microcosm_run as runner

    root, mode = Path(sys.argv[1]), sys.argv[2]
    sys.executable = str(root / "sleeper")
    out = root / "run"
    if mode == "restore":
        restore.open_run = lambda _: nullcontext(SimpleNamespace(metadata={}))
        restore._prepare_candidate = lambda *_: True
        restore.verified_bundle = lambda _: ("bundle", "manifest")
        restore.verify_candidate = lambda *_: "digest"
        restore.splice(root / "base", out, run_missing=True)
    else:
        runner._certified_release = lambda: SimpleNamespace(
            bundle_id="bundle", source_sha256="manifest"
        )
        runner._provenance = lambda _: {"dataset_sha256": "source"}
        runner.subprocess.check_output = lambda *a, **kw: ""
        if mode == "_worker":
            runner._prepared = lambda *_: {
                "chunk_count": 1,
                "chunk_paths": ["chunk.h5"],
            }
        runner.run(out, 1, None)


@pytest.mark.parametrize("mode", ["_prepare", "_worker", "restore"])
def test_child_holds_lock_after_coordinator_is_killed(tmp_path, mode):
    heavy = tmp_path / "heavy"
    heavy.write_text(
        f"#!{sys.executable}\n"
        "import subprocess, sys\n"
        "child = subprocess.Popen(sys.argv[sys.argv.index('--') + 1:])\n"
        "sys.exit(child.wait())\n"
    )
    sleeper = tmp_path / "sleeper"
    sleeper.write_text(
        f"#!{sys.executable}\n"
        "import sys, time\n"
        "from pathlib import Path\n"
        "root = Path(__file__).parent\n"
        "(root / sys.argv[3]).touch()\n"
        "for _ in range(1200):\n"
        "    if (root / 'stop').exists(): break\n"
        "    time.sleep(0.05)\n"
    )
    for executable in (heavy, sleeper):
        executable.chmod(0o755)

    run = tmp_path / "run"
    ready = tmp_path / ("_worker" if mode == "restore" else mode)
    path = f"{tmp_path}{os.pathsep}{os.environ['PATH']}"
    coordinator = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "from tests.test_run_receipt import _coordinate; _coordinate()",
            str(tmp_path),
            mode,
        ],
        env={**os.environ, "PATH": path},
    )
    try:
        deadline = time.monotonic() + 300
        while not ready.exists():
            assert coordinator.poll() is None
            assert time.monotonic() < deadline, "child never started"
            time.sleep(0.05)
        coordinator.kill()
        assert coordinator.wait(timeout=10) == -signal.SIGKILL
        with pytest.raises(RunBusy), run_writer(run):
            pass
        with pytest.raises(RunBusy), open_run(run):
            pass
    finally:
        (tmp_path / "stop").touch()
        if coordinator.poll() is None:
            coordinator.kill()
            coordinator.wait(timeout=10)

    # Allow the sleeper to exit and heavy to reap it and close its copy.
    deadline = time.monotonic() + 10
    while True:
        try:
            with run_writer(run):
                write_receipt(_run(tmp_path))
            break
        except RunBusy:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.05)
    with open_run(run):
        pass


def test_code_digest_follows_python_source_only(tmp_path):
    package = tmp_path / "pkg"
    (package / "sub").mkdir(parents=True)
    (package / "a.py").write_text("x = 1\n")
    (package / "sub" / "b.py").write_text("y = 2\n")
    (package / "README.md").write_text("doc")
    before = code_digest(package)
    (package / "README.md").write_text("changed doc")
    assert code_digest(package) == before
    (package / "sub" / "b.py").write_text("y = 3\n")
    assert code_digest(package) != before
