"""Exercise the limits through weighted check tables and the frame reader."""

import pandas as pd
import pytest

from ssi_asset_limits import admin_checks, gate


@pytest.mark.parametrize(
    "older, adults, expected",
    [
        # Ordinary sums overstate the denominators for these equal weights.
        ([0.019] * 50, [0.001] * 20, "fail"),
        # Even fsum of these equal float weights exceeds the decimal total.
        ([0.007] * 50, [0.021] * 20, "fail"),
        # Even with accurate sums, floating-point percentages round down.
        ([2.006, 98.294], [5.06, 96.14], "fail"),
        # Just below each limit, both percentages round up to the limit.
        ([3.7199999999999998, 182.28], [5.6499999999999995, 107.35], "pass"),
    ],
)
def test_new_recipient_writers_at_strict_limits(
    tmp_path, older, adults, expected
):
    people = pd.DataFrame(
        {
            "age": [65] * len(older) + [40] * len(adults),
            "person_weight": older + adults,
            "ssi_baseline": 0,
            "ssi_ten_twenty": 100,
            "ssi_no_limit": 100,
            "social_security_erased": False,
            "reported_social_security": 0,
            "reports_ssi": False,
        }
    )
    people.loc[0, "social_security_erased"] = True
    people.loc[0, "reported_social_security"] = 100
    people.loc[len(older), "reports_ssi"] = True
    admin_checks.new_recipients_with_erased_social_security(people).to_csv(
        tmp_path / gate.ERASED_TABLE, index=False
    )
    admin_checks.new_recipients_by_reporting(people).to_csv(
        tmp_path / gate.REPORTING_TABLE, index=False
    )
    items = gate._items(tmp_path, None, None)
    for key, limit in [("G2", 2), ("G5", 5)]:
        assert items[key]["status"] == expected
        assert items[key]["measured"] == limit


def _current_law_items(directory, ages, weights, receives_ss):
    people = pd.DataFrame(
        {
            "age": ages,
            "person_weight": weights,
            "ssi_baseline": 100,
            "has_social_security": receives_ss,
        }
    )
    admin_checks.recipients_with_social_security(people).to_csv(
        directory / gate.SOCIAL_SECURITY_TABLE, index=False
    )
    return gate._items(directory, None, None)


@pytest.mark.parametrize(
    "band, weights, expected",
    [
        ("18-64", [3_710_490.03, 0.01, 0.01], 3_710_490.05),
        ("18-64", [4_101_067.47, 0.24, 0.24], 4_101_067.95),
        ("65+", [2_263_034.88, 0.01, 0.01], 2_263_034.90),
        ("65+", [2_501_248.74, 0.18, 0.18], 2_501_249.10),
    ],
)
def test_recipient_writer_at_inclusive_count_limits(
    tmp_path, band, weights, expected
):
    if band == "18-64":
        ages, other = [60, 60, 60, 72], gate.COUNTS["65+"]
    else:
        ages, other = [72, 72, 72, 60], gate.COUNTS["18-64"]
    item = _current_law_items(tmp_path, ages, weights + [other], True)["G1"]
    assert item["measured"][band] == expected
    assert item["status"] == "pass"


@pytest.mark.parametrize(
    "weights, expected",
    [
        ([1_122_703.71312, 1_259_438.68688], 47.13),
        ([1_519_178.752, 743_861.248], 67.13),
    ],
)
def test_overlap_writer_at_inclusive_limits(tmp_path, weights, expected):
    item = _current_law_items(
        tmp_path, [66, 66, 60], weights + [3_905_779], [True, False, False]
    )["G3"]
    assert item["status"] == "pass"
    assert item["measured"] == expected


def _marriage_item(path, storage, weights, code):
    people = pd.DataFrame(
        {"age": [65, 66], "person_household_id": [1, 2], "A_MARITL": [1, code]}
    )
    households = pd.DataFrame(
        {"household_id": [1, 2], "household_weight": weights}
    )
    with pd.HDFStore(path, "w") as store:
        store.put("person", people, format=storage)
        store.put("household", households, format=storage)
    return gate._items(None, path, None)["G4"]


@pytest.mark.parametrize("storage", ["fixed", "table"])
@pytest.mark.parametrize("code", [-1, 0, 4.5, 8, float("inf"), float("nan")])
def test_invalid_older_marital_code_is_unknown(tmp_path, storage, code):
    item = _marriage_item(tmp_path / "frame.h5", storage, [56, 44], code)
    assert item["status"] == "unknown"
    assert item["measured"] is None


@pytest.mark.parametrize(
    "weights, expected", [([1073.1, 1026.9], 51.1), ([1160.9, 739.1], 61.1)]
)
def test_married_frame_at_inclusive_limits(tmp_path, weights, expected):
    item = _marriage_item(tmp_path / "frame.h5", "fixed", weights, 7)
    assert item["status"] == "pass"
    assert item["measured"] == expected


def test_married_frame_just_above_limit_rounds_to_limit(tmp_path):
    # 61.1% of 104 is 63.544, just below the actual married weight.
    weights = [63.544000000000004, 40.455999999999996]
    item = _marriage_item(tmp_path / "frame.h5", "fixed", weights, 7)
    assert item["measured"] == 61.1
    assert item["status"] == "fail"
