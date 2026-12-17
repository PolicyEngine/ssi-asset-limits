"""From worker tables through assembly and the receipt to the gate.

The runner's workers write gzipped CSVs, assembly parses them from the
receipted bytes, and the gate recomputes its tables from the sealed run.
Shares that sit exactly on a strict limit must fail, and one a single ulp
below it must pass, so no step may round a weight.
"""

import math

import numpy as np
import pytest

from ssi_asset_limits import gate
from ssi_asset_limits import microcosm_run as runner
from ssi_asset_limits.admin_checks import SOCIAL_SECURITY_COLUMNS
from tests.test_microcosm_chunks import synthetic_tables
from tests.test_runner_workflow import G2, G5, build_workflow

# People 41 and 45 are 65 or older; 101 and 102 are 18 to 64. All four
# become recipients under both reforms. Person 41 reported Social Security
# the frame does not carry; person 101 reported SSI. Person 90 receives SSI
# under current law, so the current-law tables have a denominator.
AGES = [70, 68, 25, 42, 30]
NEW = {41: 600.0, 45: 600.0, 90: 600.0, 101: 600.0, 102: 600.0}
NONE = {**dict.fromkeys(NEW, 0.0), 90: 600.0}


def sealed_run(tmp_path, monkeypatch, erased_weight, before_run=None):
    tables = synthetic_tables()
    person = tables["/person"]
    person["age"] = np.array(AGES, dtype="int16")
    person["person_weight"] = [erased_weight, G2[1], 7.0, *G5]
    person["person_source_id"] = [1, 2, 3, 4, 5]
    person["SSI_VAL"] = [0.0, 0.0, 0.0, 500.0, 0.0]
    person["SS_VAL"] = [9_000.0, 0.0, 0.0, 0.0, 0.0]
    for column in SOCIAL_SECURITY_COLUMNS:
        person[column] = 0.0
    tables["/household"]["household_weight"] = [*G2, 7.0]
    values = {
        None: {("ssi", "person"): NONE},
        (10_000, 20_000): {("ssi", "person"): NEW},
        (1e12, 1e12): {("ssi", "person"): NEW},
    }
    out, _ = build_workflow(tmp_path, monkeypatch, tables, values)
    if before_run is not None:
        before_run()
    runner.run(out, 3, None, None)
    return out


def items(tmp_path, monkeypatch, erased_weight):
    out = sealed_run(tmp_path, monkeypatch, erased_weight)
    report = gate.evaluate_gate(out, out_dir=tmp_path / "gate")
    assert report["passed"] is False  # G1, G3, G4 and G6 cannot pass here
    return report["items"]


def test_exact_strict_limits_fail_end_to_end(tmp_path, monkeypatch):
    found = items(tmp_path, monkeypatch, G2[0])
    assert found["G2"]["status"] == "fail"
    assert float(found["G2"]["measured"]) == 2.0
    assert found["G5"]["status"] == "fail"
    assert float(found["G5"]["measured"]) == 5.0


def test_one_ulp_below_the_limit_passes_end_to_end(tmp_path, monkeypatch):
    found = items(tmp_path, monkeypatch, math.nextafter(G2[0], 0))
    assert found["G2"]["status"] == "pass"
    assert found["G5"]["status"] == "fail"


def test_edited_worker_table_stops_the_gate(tmp_path, monkeypatch):
    out = sealed_run(tmp_path, monkeypatch, G2[0])
    persons = out / "persons.csv.gz"
    data = bytearray(persons.read_bytes())
    data[-1] ^= 0xFF  # a gzip trailer's last byte is often already zero
    persons.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="persons.csv.gz differs"):
        gate.evaluate_gate(out, out_dir=tmp_path / "gate")
