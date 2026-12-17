import json

import pytest

from ssi_asset_limits import gate

FILES = {
    "G1": "us_ssi_take_up.json",
    "G3": "us_ssi_social_security_holdout.json",
    "G4": "us_population_structure_holdout.json",
}


@pytest.fixture
def holdouts():
    return {
        "G1": {
            "age_bands": [
                {"age_band": "18_64", "selected_recipient_weight": 3905779},
                {"age_band": "65_plus", "selected_recipient_weight": 2382142},
            ]
        },
        "G3": {
            "release_id": "a",
            "status": "available",
            "age_bands": [
                {
                    "age_band": "65_plus",
                    "share": 0.4713,
                    "weighted_ssi_recipients": 10000,
                    "weighted_concurrent_recipients": 4713,
                }
            ],
        },
        "G4": {
            "release_id": "a",
            "status": "available",
            "marital_status_65_plus": {
                "by_sex": [
                    {
                        "sex": "all",
                        "weighted_people": 100,
                        "weighted_people_unknown_status": 0,
                        "statuses": [
                            {"status": "married", "share": 0.56},
                            {"status": "widowed", "share": 0.44},
                        ],
                    }
                ]
            },
        },
    }


def preview(directory, holdouts):
    for key, data in holdouts.items():
        (directory / FILES[key]).write_text(json.dumps(data))
    report = gate.release_preview(directory)
    assert report["passed"] is None
    return report["items"]


def test_preview_valid_measurements_still_cannot_approve(tmp_path, holdouts):
    items = preview(tmp_path, holdouts)
    assert all(item["status"] == "pass" for item in items.values())


@pytest.mark.parametrize("key", FILES)
def test_preview_duplicate_json_key(tmp_path, holdouts, key):
    doc = json.dumps(holdouts[key])
    (tmp_path / FILES[key]).write_text(
        '{"variant":"resource_deeming","variant":null,' + doc[1:]
    )
    items = gate.release_preview(tmp_path)["items"]
    assert items[key]["status"] == "unknown"


@pytest.mark.parametrize(
    ("total", "capacity"),
    [(0, 0), (0, 4_000_000), (6_287_921, 0), (6_287_921, None)],
)
def test_preview_selected_total_and_capacity(
    tmp_path, holdouts, total, capacity
):
    take_up = holdouts["G1"]
    take_up["selected_recipient_weight_total"] = total
    take_up["age_bands"][0]["candidate_capacity"] = capacity
    assert preview(tmp_path, holdouts)["G1"]["status"] == "unknown"


def test_preview_selection_within_candidate_bounds(tmp_path, holdouts):
    adult = holdouts["G1"]["age_bands"][0]
    adult.update(
        reporter_candidate_floor=3_905_779, candidate_capacity=3_905_779
    )
    assert preview(tmp_path, holdouts)["G1"]["status"] == "pass"
    adult.update(
        reporter_candidate_floor=3_905_780, candidate_capacity=4_000_000
    )
    assert preview(tmp_path, holdouts)["G1"]["status"] == "unknown"


@pytest.mark.parametrize("key", ["G1", "G3"])
def test_preview_conflicting_age_bounds(tmp_path, holdouts, key):
    older = holdouts[key]["age_bands"][-1]
    assert older["age_band"] == "65_plus"
    older.update(minimum_age=18, maximum_age=64)
    assert preview(tmp_path, holdouts)[key]["status"] == "unknown"


def test_preview_population_partitions(tmp_path, holdouts):
    groups = holdouts["G4"]["marital_status_65_plus"]["by_sex"]
    groups.extend(
        [
            dict(groups[0], sex="male", weighted_people=29_000_000),
            dict(groups[0], sex="female", weighted_people=32_200_000),
        ]
    )
    assert preview(tmp_path, holdouts)["G4"]["status"] == "unknown"
    groups[0]["weighted_people"] = 61_200_000
    assert preview(tmp_path, holdouts)["G4"]["status"] == "pass"
    groups[1]["statuses"] = [
        {"status": "married", "share": 0.6},
        {"status": "widowed", "share": 0.4},
    ]
    assert preview(tmp_path, holdouts)["G4"]["status"] == "unknown"


@pytest.mark.parametrize("key", FILES)
def test_preview_mixed_release_ids(tmp_path, holdouts, key):
    holdouts[key]["release_id"] = "b"
    items = preview(tmp_path, holdouts)
    assert all(item["status"] == "unknown" for item in items.values())


@pytest.mark.parametrize("key", FILES)
def test_preview_unavailable(tmp_path, holdouts, key):
    holdouts[key]["status"] = "unavailable"
    items = preview(tmp_path, holdouts)
    assert items[key]["status"] == "unknown"


@pytest.mark.parametrize("key", ["G3", "G4"])
@pytest.mark.parametrize("field", ["status", "release_id"])
def test_preview_missing_holdout_metadata(tmp_path, holdouts, key, field):
    del holdouts[key][field]
    assert preview(tmp_path, holdouts)[key]["status"] == "unknown"


@pytest.mark.parametrize(
    "change",
    [
        {"weighted_ssi_recipients": 0},
        {"weighted_concurrent_recipients": None},
        {"share": 0.57},
        {"share": 0.47130000000000005},
    ],
)
def test_preview_bad_overlap_counts(tmp_path, holdouts, change):
    holdouts["G3"]["age_bands"][0].update(change)
    assert preview(tmp_path, holdouts)["G3"]["status"] == "unknown"


@pytest.mark.parametrize(
    ("group_change", "married_change"),
    [
        ({"weighted_people": 0}, {}),
        ({"weighted_people_unknown_status": 1}, {}),
        ({}, {"share": 0.55}),
        ({}, {"weighted_people": 80}),
    ],
)
def test_preview_bad_marital_counts(
    tmp_path, holdouts, group_change, married_change
):
    group = holdouts["G4"]["marital_status_65_plus"]["by_sex"][0]
    group.update(group_change)
    group["statuses"][0].update(married_change)
    assert preview(tmp_path, holdouts)["G4"]["status"] == "unknown"


def test_preview_validates_every_supplied_status_count(tmp_path, holdouts):
    group = holdouts["G4"]["marital_status_65_plus"]["by_sex"][0]
    group["statuses"][1]["weighted_people"] = 90
    assert preview(tmp_path, holdouts)["G4"]["status"] == "unknown"


def test_preview_preserves_digits_just_outside_count_limit(tmp_path):
    (tmp_path / FILES["G1"]).write_text(
        '{"age_bands":[{"age_band":"18_64",'
        '"selected_recipient_weight":3710490.04999999999},'
        '{"age_band":"65_plus","selected_recipient_weight":2382142}]}'
    )
    counts = gate.release_preview(tmp_path)["items"]["G1"]
    assert counts["by_age"] == {"18-64": "fail", "65+": "pass"}
