import json
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from ssi_asset_limits import gate
from ssi_asset_limits.admin_checks import FINGERPRINT_FILE, run_fingerprint

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results/admin-checks"
HOLDOUTS = ROOT / "tests/fixtures/release-3b3de63"


@given(
    st.lists(
        st.sampled_from(["pass", "fail", "unknown"]), min_size=6, max_size=6
    ),
    st.sampled_from(tuple(gate.ITEMS)),
)
def test_gate_requires_all_six_passes(statuses, key):
    items = {
        name: {"status": status}
        for name, status in zip(gate.ITEMS, statuses, strict=True)
    }
    assert gate.gate_passes(items) == (set(statuses) == {"pass"})
    items[key]["status"] = "unknown"
    assert not gate.gate_passes(items)
    del items[key]
    assert not gate.gate_passes(items)


# (benchmark, limit, relative, inclusive) for G1 (both bands), G2-G5.
RULES = [
    *((target, 5, True, True) for target in gate.COUNTS.values()),
    (0, 2, False, False),
    (57.13, 10, False, True),
    (56.1, 5, False, True),
    (0, 5, False, False),
]


@given(
    st.sampled_from(RULES),
    st.sampled_from([-1, 1]),
    st.integers(1, 100000),
)
def test_bounds_at_and_beside_the_edge(rule, side, millionths):
    benchmark, limit, relative, inclusive = rule
    target = Decimal(str(benchmark))
    radius = target * limit / 100 if relative else Decimal(limit)
    direction = side if target else 1
    edge = target + direction * radius
    step = direction * Decimal(millionths) / 1_000_000
    kwargs = {"relative": relative, "inclusive": inclusive}
    at_edge = gate._status(edge, benchmark, limit, **kwargs)
    assert at_edge == ("pass" if inclusive else "fail")
    assert gate._status(edge + step, benchmark, limit, **kwargs) == "fail"
    assert gate._status(edge - step, benchmark, limit, **kwargs) == "pass"


@pytest.mark.parametrize(
    ("key", "table", "band", "column", "limit"),
    [
        ("G2", gate.ERASED_TABLE, "65 or older", "new_recipients", 2),
        ("G5", gate.REPORTING_TABLE, "18-64", "recipients", 5),
    ],
)
def test_fewer_than_means_the_limit_itself_fails(
    inputs, key, table, band, column, limit
):
    _, checks, _, _ = inputs
    (checks / table).write_text(
        f"age_band,scenario,share_pct,{column}\n"
        f"{band},ten_twenty,{limit},100\n"
    )
    report = gate.evaluate_gate(*inputs)
    assert report["items"][key]["status"] == "fail"
    assert f"<{limit}%" in gate.markdown(report)


@given(
    st.sampled_from(RULES),
    st.integers(-2000, 2000),
    st.integers(0, 1000),
)
def test_moving_toward_benchmark_cannot_lose_a_pass(rule, offset, fraction):
    benchmark, limit, relative, inclusive = rule
    kwargs = {"relative": relative, "inclusive": inclusive}
    target = Decimal(str(benchmark))
    radius = target * limit / 100 if relative else Decimal(limit)
    delta = radius * (offset if target else abs(offset)) / 1000
    far = target + delta
    near = target + delta * fraction / 1000
    if gate._status(far, benchmark, limit, **kwargs) == "pass":
        assert gate._status(near, benchmark, limit, **kwargs) == "pass"


def write_frame(path, storage="table", foreign_key="person_household_id"):
    people = pd.DataFrame(
        {
            foreign_key: [21, 21, 12, 12, 13, 45],
            "age": [65, 72, 80, 66, 95, 64],
            "A_MARITL": [1, 2, 3, 4, 7, 1],
            "person_weight": [9, 1, 1, 1, 1, 1],
        }
    )
    households = pd.DataFrame(
        {
            "household_id": [12, 13, 21, 45],
            "household_weight": [16.0, 28.0, 20.0, 1000.0],
        }
    )
    with pd.HDFStore(path, "w") as store:
        store.put("person", people, format=storage)
        store.put("household", households, format=storage)
    return path


@pytest.mark.parametrize("storage", ["fixed", "table"])
@pytest.mark.parametrize("key", ["person_household_id", "household_id"])
def test_g4_maps_households_and_counts_all_three_codes(tmp_path, storage, key):
    path = write_frame(tmp_path / "frame.h5", storage, key)
    # (20 + 20 + 16) / (20 + 20 + 16 + 16 + 28)
    assert gate.married_share_pct(path) == pytest.approx(56)


def test_g4_unknown_if_weight_cannot_be_mapped(tmp_path):
    path = write_frame(tmp_path / "frame.h5")
    with pd.HDFStore(path, "a") as store:
        store.put("household", store["household"].iloc[1:])
    assert gate.married_share_pct(path) is None


@pytest.fixture(scope="module")
def frame_path(tmp_path_factory):
    return write_frame(tmp_path_factory.mktemp("gate") / "frame.h5")


@pytest.fixture
def inputs(tmp_path, frame_path):
    run = tmp_path / "run"
    run.mkdir()
    checks = tmp_path / "checks"
    checks.mkdir()
    chunk = run / "chunk.h5"
    chunk.write_bytes(b"fixture")
    (run / "persons.csv.gz").write_bytes(b"people")
    (run / "persons_diagnostics.csv.gz").write_bytes(b"diagnostics")
    (run / "run_metadata.json").write_text(
        json.dumps(
            {
                "diagnostics": {"chunk_paths": [str(chunk)]},
                "provenance": {"dataset_sha256": gate.sha256_file(frame_path)},
            }
        )
    )
    (checks / FINGERPRINT_FILE).write_text(json.dumps(run_fingerprint(run)))
    (checks / gate.SOCIAL_SECURITY_TABLE).write_text(
        "age_band,policyengine_recipients,policyengine_share_pct\n"
        "65 or older,2382142,47.13\n18-64,3905779,0\n"
    )
    (checks / gate.ERASED_TABLE).write_text(
        "age_band,scenario,share_pct,new_recipients\n"
        "65 or older,no_limit,90,100\n65 or older,ten_twenty,1.99,100\n"
    )
    (checks / gate.REPORTING_TABLE).write_text(
        "age_band,scenario,share_pct,recipients\n"
        "65 or older,ten_twenty,90,100\n18-64,ten_twenty,4.99,100\n"
    )
    review = tmp_path / "review.md"
    review.write_text("VERDICT: APPROVE with notes\n")
    return run, checks, frame_path, review


def test_cli_writes_a_verified_pass_then_fails_closed(
    inputs, tmp_path, capsys
):
    run, checks, frame, review = inputs
    output = tmp_path / "out"
    args = [str(run), "--checks-dir", str(checks), "--out-dir", str(output)]
    assert (
        gate.main(args + ["--frame", str(frame), "--review", str(review)]) == 0
    )
    result = json.loads((output / "gate.json").read_text())
    assert result["passed"] is True
    assert (output / "gate.md").read_text() == capsys.readouterr().out
    for item in result["items"].values():
        assert item["status"] == "pass"
        assert item.keys() >= {"measured", "benchmark", "threshold", "source"}
    assert gate.main(args) == 1
    result = json.loads((output / "gate.json").read_text())
    assert result["passed"] is False
    for key in ("G4", "G6"):
        assert result["items"][key]["status"] == "unknown"


@pytest.mark.parametrize("name", ["persons.csv.gz", "chunk.h5"])
def test_refuse_mixed_runs(inputs, name):
    run, checks, _, _ = inputs
    (run / name).write_bytes(b"changed")
    with pytest.raises(ValueError, match="different run"):
        gate.evaluate_gate(*inputs)


def test_cli_refuses_a_mismatch_before_writing(inputs, tmp_path, capsys):
    run, checks, _, _ = inputs
    (checks / FINGERPRINT_FILE).write_text("{}")
    output = tmp_path / "out"
    with pytest.raises(SystemExit) as caught:
        gate.main(
            [str(run), "--checks-dir", str(checks), "--out-dir", str(output)]
        )
    assert caught.value.code == 2
    assert "different run" in capsys.readouterr().err
    assert not output.exists()


def test_one_bad_age_band_blocks_approval(inputs):
    _, checks, _, _ = inputs
    path = checks / gate.SOCIAL_SECURITY_TABLE
    path.write_text(path.read_text().replace("2382142", "3000000"))
    result = gate.evaluate_gate(*inputs)
    assert not result["passed"]
    counts = result["items"]["G1"]
    assert counts["status"] == "fail"
    assert counts["by_age"] == {"18-64": "pass", "65+": "fail"}


def test_unverifiable_fingerprint_cannot_supply_measurements(inputs):
    run, _, _, _ = inputs
    (run / "chunk.h5").unlink()
    report = gate.evaluate_gate(*inputs)
    assert not report["passed"]
    for key in ("G1", "G2", "G3", "G5"):
        assert report["items"][key]["status"] == "unknown"


@pytest.mark.parametrize("provenance", [{}, {"dataset_sha256": ""}, None])
def test_g4_needs_the_runs_dataset_hash(inputs, provenance):
    run, checks, frame, review = inputs
    path = run / "run_metadata.json"
    metadata = json.loads(path.read_text())
    metadata["provenance"] = provenance
    path.write_text(json.dumps(metadata))
    # The fingerprint covers outputs and chunks, not the metadata file.
    result = gate.evaluate_gate(run, checks, frame, review)
    assert not result["passed"]
    assert "no dataset SHA-256" in result["note"]
    assert result["items"]["G4"]["status"] == "unknown"


def test_unverified_run_still_checks_the_frame(inputs, tmp_path):
    run, checks, _, review = inputs
    (run / "chunk.h5").unlink()
    other = write_frame(tmp_path / "other.h5", storage="fixed")
    result = gate.evaluate_gate(run, checks, other, review)
    assert result["items"]["G4"]["status"] == "unknown"
    assert "SHA-256" in result["note"]


def test_g4_rejects_a_frame_from_another_run(inputs, tmp_path):
    run, checks, _, review = inputs
    other = write_frame(tmp_path / "other.h5", storage="fixed")
    result = gate.evaluate_gate(run, checks, other, review)
    assert not result["passed"]
    assert "SHA-256" in result["note"]
    assert result["items"]["G4"]["status"] == "unknown"


@pytest.mark.parametrize(
    "row",
    [
        None,
        "18-64,ten_twenty,nan,100",
        "18-64,ten_twenty,0,0",
        "18-64,no_limit,2,100",
        "18-64,ten_twenty,-10,100",
    ],
)
def test_missing_or_invalid_share_is_unknown(inputs, row):
    _, checks, _, _ = inputs
    path = checks / gate.REPORTING_TABLE
    if row is None:
        path.unlink()
    else:
        path.write_text("age_band,scenario,share_pct,recipients\n" + row)
    report = gate.evaluate_gate(*inputs)
    assert not report["passed"]
    assert report["items"]["G5"]["status"] == "unknown"


@pytest.mark.parametrize(
    ("content", "status"),
    [
        ("VERDICT: SHIP\n", "pass"),
        ("VERDICT: APPROVE — reviewed\n", "pass"),
        ("VERDICT: REVISE\nVERDICT: APPROVE\n", "fail"),
        ("  VERDICT: SHIP", "fail"),
        (None, "unknown"),
    ],
)
def test_review_only_uses_first_line(tmp_path, content, status):
    review = tmp_path / "review"
    if content is not None:
        review.write_text(content)
    assert gate._review(review)["status"] == status


def test_committed_checks_are_diagnostic_only(tmp_path):
    assert (
        gate.main(
            ["--archived-checks", str(ARCHIVE), "--out-dir", str(tmp_path)]
        )
        == 1
    )
    report = json.loads((tmp_path / "gate.json").read_text())
    assert not report["passed"]
    assert "Unverified" in report["note"]
    items = report["items"]
    assert items["G1"]["status"] == "pass"
    assert items["G3"]["benchmark"] == 57.13
    for key, expected in [("G2", 53.85), ("G3", 16.09), ("G5", 15.24)]:
        assert items[key]["status"] == "fail"
        assert round(items[key]["measured"], 2) == expected
    assert items["G4"]["status"] == items["G6"]["status"] == "unknown"


def test_release_preview_uses_the_gates_benchmarks(capsys):
    assert gate.main(["--release-holdouts", str(HOLDOUTS)]) == 0
    preview = gate.release_preview(HOLDOUTS)
    assert preview["passed"] is None
    assert "preview" in capsys.readouterr().out
    items = preview["items"]
    assert set(items) == {"G1", "G3", "G4"}
    for item in items.values():
        assert item["status"] == "fail"
        assert item["difference"] in gate.markdown(preview)
    assert items["G1"]["by_age"] == {"18-64": "fail", "65+": "pass"}
    assert round(items["G1"]["measured"]["18-64"]) == 4_748_357
    assert items["G1"]["benchmark"] == gate.COUNTS
    assert round(items["G3"]["measured"], 1) == 37.9
    assert items["G3"]["benchmark"] == gate.OVERLAP_PCT
    assert round(items["G4"]["measured"], 1) == 70.4
    assert items["G4"]["benchmark"] == gate.MARRIED_PCT
    # The build's own references appear as context only.
    assert "56.16%" in items["G4"]["difference"]
    assert "57.13%" in items["G3"]["difference"]


def test_a_build_cannot_move_the_preview_benchmark(tmp_path):
    for file in HOLDOUTS.glob("*.json"):
        data = json.loads(file.read_text())
        for band in data.get("age_bands") or []:
            # Retarget every band to what the build delivered or measured.
            if "selected_recipient_weight" in band:
                band["target"] = band["selected_recipient_weight"]
            if "share" in band:
                band["benchmark_share"] = band["share"]
        marital = data.get("marital_status_65_plus") or {}
        for sex in marital.get("by_sex") or []:
            for status in sex["statuses"]:
                status["benchmark_share"] = status["share"]
        (tmp_path / file.name).write_text(json.dumps(data))
    items = gate.release_preview(tmp_path)["items"]
    assert items["G1"]["by_age"] == {"18-64": "fail", "65+": "pass"}
    assert items["G3"]["status"] == items["G4"]["status"] == "fail"


def test_release_diagnostics_missing_is_unknown(tmp_path):
    items = gate.release_preview(tmp_path)["items"]
    assert all(item["status"] == "unknown" for item in items.values())
    for file in HOLDOUTS.glob("*.json"):
        (tmp_path / file.name).write_text(
            '{"age_bands": null, "marital_status_65_plus": null}'
        )
    items = gate.release_preview(tmp_path)["items"]
    assert all(item["status"] == "unknown" for item in items.values())
