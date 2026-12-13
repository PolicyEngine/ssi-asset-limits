"""Sensitivity: restore CPS-reported Social Security erased by the PUF channel.

PolicyEngine/microcosm#1178: on `puf_tax_detail` support rows the four Social
Security components are replaced by PUF-model predictions, and a zero
prediction erases a benefit the CPS respondent reported (`SS_VAL > 0`).

This script reruns only the households that contain such a person, with the
CPS amount restored, and splices them into a finished certified run. Every
other household's inputs are unchanged, and households are computed
independently, so the spliced tables are what a full run on the repaired
population would give. The restored amount goes to the retirement component
at 62 and over and to the disability component below 62; SSI counts every
component the same way, so the split does not change SSI.

This is a diagnostic. The repaired population is not recalibrated, so its
current-law SSI caseload no longer matches SSA's, and it is never published
as the estimate.

    python scripts/ss_restore_sensitivity.py <certified run dir> <out dir>
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from ssi_asset_limits.microcosm_chunks import ENTITIES, _subset_extra_table
from ssi_asset_limits.microcosm_run import (
    SCENARIOS,
    _certified_release,
    _finished,
    _merge_scenarios,
    _read_marker,
    chunks_match,
    sha256_file,
    verified_bundle,
    verify_candidate,
    write_marker,
    write_run_metadata,
)

CANDIDATE = Path("chunks/affected_households_repaired.h5")

COMPONENTS = [
    "social_security_retirement",
    "social_security_disability",
    "social_security_survivors",
    "social_security_dependents",
]


def affected_households(person: pd.DataFrame) -> set:
    modeled = person[COMPONENTS].sum(axis=1)
    erased = (person["SS_VAL"] > 0) & (modeled <= 0)
    return set(person.loc[erased, "person_household_id"])


def restore(person: pd.DataFrame) -> pd.DataFrame:
    person = person.copy()
    modeled = person[COMPONENTS].sum(axis=1)
    erased = (person["SS_VAL"] > 0) & (modeled <= 0)
    older = person["age"] >= 62
    person.loc[erased & older, "social_security_retirement"] = person.loc[
        erased & older, "SS_VAL"
    ]
    person.loc[erased & ~older, "social_security_disability"] = person.loc[
        erased & ~older, "SS_VAL"
    ]
    return person


def build_candidate(chunk_paths: list[str], destination: Path) -> dict:
    """Write one H5 holding only the affected households, repaired."""

    collected: dict[str, list] = {}
    restored_rows = 0
    for path in chunk_paths:
        with pd.HDFStore(path, "r") as store:
            tables = {key: store[key] for key in store.keys()}
        person = tables["/person"]
        households = affected_households(person)
        if not households:
            continue
        keep = person["person_household_id"].isin(households)
        repaired = restore(person.loc[keep])
        restored_rows += int(
            (
                repaired[COMPONENTS].sum(axis=1)
                != person.loc[keep, COMPONENTS].sum(axis=1)
            ).sum()
        )
        selected = {
            "person": set(repaired["person_id"]),
            "household": households,
            "marital_unit": set(repaired["person_marital_unit_id"]),
            "tax_unit": set(repaired["person_tax_unit_id"]),
            "spm_unit": set(repaired["person_spm_unit_id"]),
            "family": set(repaired["person_family_id"]),
        }
        for key, value in tables.items():
            entity = key.strip("/")
            if entity == "person":
                subset = repaired
            elif entity in ENTITIES:
                subset = value.loc[
                    value[f"{entity}_id"].isin(selected[entity])
                ]
            elif key == "/_time_period":
                subset = value
            else:
                subset = _subset_extra_table(value, selected)
            collected.setdefault(key, []).append(subset)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with pd.HDFStore(destination, "w", complevel=1, complib="zlib") as out:
        for key, parts in collected.items():
            value = parts[0] if key == "/_time_period" else pd.concat(parts)
            out.put(key, value, format="fixed")
    return {
        "households": int(sum(len(p) for p in collected["/household"])),
        "persons": int(sum(len(p) for p in collected["/person"])),
        "restored_person_rows": restored_rows,
        "sha256": sha256_file(destination),
    }


def _run_scenario(candidate: Path, scenario: str, destination: Path) -> None:
    subprocess.run(
        [
            "heavy",
            "--mem",
            "8",
            "--",
            sys.executable,
            "-m",
            "ssi_asset_limits.microcosm_run",
            "_worker",
            "--chunk",
            str(candidate),
            "--scenario",
            scenario,
            "--out-dir",
            str(destination),
        ],
        check=True,
    )


def run_scenarios(
    metadata: dict, out_dir: Path, *, run_missing: bool = False
) -> tuple[dict, list[dict]]:
    """Verify the candidate and workers, optionally running missing ones."""
    bundle_id, manifest_sha256 = verified_bundle(metadata)
    candidate = out_dir / CANDIDATE
    summary = _read_marker(out_dir / "candidate.json")
    candidate_sha256 = verify_candidate(candidate, summary, metadata)
    receipts = (out_dir / "workers").glob("*/receipt.json")
    if any(path.parent.name not in SCENARIOS for path in receipts):
        raise ValueError("Unexpected sensitivity worker receipt")
    workers = []
    for scenario in SCENARIOS:
        destination = out_dir / "workers" / scenario
        path = destination / "receipt.json"
        if run_missing and not path.exists():
            _run_scenario(candidate, scenario, destination)
        receipt = _finished(
            destination,
            candidate,
            scenario,
            bundle_id,
            bundle_manifest_sha256=manifest_sha256,
        )
        if receipt is None or receipt["chunk_sha256"] != candidate_sha256:
            raise ValueError(
                f"{scenario}: worker bundle, candidate or output hash mismatch"
            )
        receipt["finished_at"] = datetime.fromtimestamp(
            path.stat().st_mtime, UTC
        ).isoformat()
        workers.append(receipt)
    commits = {receipt.get("code_commit") for receipt in workers}
    if len(commits) != 1 or None in commits:
        raise ValueError(
            f"workers ran under commits {sorted(map(str, commits))}"
        )
    if any(receipt.get("code_dirty") is not False for receipt in workers):
        raise ValueError("a worker ran with uncommitted changes")
    return summary, workers


def splice(
    certified: Path,
    metadata: dict,
    out_dir: Path,
    *,
    run_missing: bool = False,
) -> None:
    """Replace affected households only after checking all three scenarios."""
    if (out_dir / "run_metadata.json").exists():
        raise ValueError("out-dir already contains a completed run")
    run_scenarios(metadata, out_dir, run_missing=run_missing)
    workers = out_dir / "workers"
    for name, identifier in (
        ("persons", "person_id"),
        ("households", "household_id"),
        ("persons_diagnostics", "person_id"),
    ):
        base = pd.read_csv(certified / f"{name}.csv.gz")
        repaired = _merge_scenarios(workers, name, identifier)
        replaced = base[identifier].isin(repaired[identifier])
        if replaced.sum() != len(repaired):
            raise ValueError(f"{name}: repaired ids do not match the run")
        spliced = pd.concat(
            [base.loc[~replaced], repaired[base.columns]], ignore_index=True
        )
        spliced.to_csv(out_dir / f"{name}.csv.gz", index=False)


def main() -> None:
    certified, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((certified / "run_metadata.json").read_text())
    if (out_dir / "run_metadata.json").exists():
        raise ValueError("out-dir already contains a completed run")
    diagnostics = metadata["diagnostics"]
    if diagnostics.get("variant") is not None:
        raise ValueError("Expected a certified run, got a sensitivity")
    release = _certified_release()
    if verified_bundle(metadata) != (release.bundle_id, release.source_sha256):
        raise ValueError("Installed bundle differs from the certified run")
    source_sha256 = metadata["provenance"]["dataset_sha256"]
    if diagnostics.get("source_sha256") != source_sha256:
        raise ValueError("Certified source does not match provenance")
    candidate = out_dir / CANDIDATE
    if not candidate.exists():
        if not chunks_match(diagnostics):
            raise ValueError("Certified source chunks failed verification")
        marker = out_dir / "candidate.json"
        marker.unlink(missing_ok=True)
        summary = build_candidate(diagnostics["chunk_paths"], candidate)
        summary.update(
            source_sha256=source_sha256,
            bundle_manifest_sha256=release.source_sha256,
        )
        write_marker(marker, summary)
    splice(certified, metadata, out_dir, run_missing=True)
    write_metadata(certified, metadata, out_dir)


def write_metadata(certified: Path, metadata: dict, out_dir: Path) -> None:
    """Describe this rerun, not the certified run it was spliced into."""

    candidate, workers = run_scenarios(metadata, out_dir)
    provenance = dict(metadata["provenance"])
    provenance["generated_at"] = max(r["finished_at"] for r in workers)
    provenance["code_commit"] = workers[0]["code_commit"]
    provenance["method_note"] += (
        " Sensitivity, not the certified population: households where the "
        "PUF channel erased a CPS-reported Social Security benefit were rerun "
        "with that benefit restored (PolicyEngine/microcosm#1178) and spliced "
        "into the certified run, without redrawing claiming flags."
    )
    certified_diagnostics = metadata["diagnostics"]
    diagnostics = {
        key: certified_diagnostics[key]
        for key in (
            "household_count",
            "person_count",
            "source_uri",
            "source_sha256",
            "annualization",
            "bundle_manifest_sha256",
        )
    }
    # The certified chunks still hold the erased Social Security; the
    # repaired households are in the candidate file.
    diagnostics["certified_chunk_paths"] = certified_diagnostics["chunk_paths"]
    diagnostics["repaired_chunk"] = str(out_dir / CANDIDATE)
    diagnostics["variant"] = "restore_cps_social_security"
    diagnostics["candidate"] = candidate
    diagnostics["spliced_into"] = {
        "run": str(certified),
        "code_commit": metadata["provenance"]["code_commit"],
        "generated_at": metadata["provenance"]["generated_at"],
    }
    diagnostics["workers"] = workers
    diagnostics["output_weight_totals"] = {
        entity: float(
            pd.read_csv(
                out_dir / f"{entity}s.csv.gz", usecols=[f"{entity}_weight"]
            )[f"{entity}_weight"].sum()
        )
        for entity in ("person", "household")
    }
    write_run_metadata(out_dir, provenance, diagnostics)


if __name__ == "__main__":
    main()
