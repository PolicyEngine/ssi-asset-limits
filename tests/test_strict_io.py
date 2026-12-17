import gzip

import pytest

from ssi_asset_limits.strict_io import (
    check_csv_shape,
    load_json_bytes,
    read_csv_bytes,
)


def test_duplicate_json_keys_are_refused_at_any_depth():
    with pytest.raises(ValueError, match="duplicate JSON key 'variant'"):
        load_json_bytes(b'{"variant": "resource_deeming", "variant": null}')
    with pytest.raises(ValueError, match="duplicate JSON key 'tables'"):
        load_json_bytes(b'{"a": {"tables": 1, "tables": 2}}')


@pytest.mark.parametrize("constant", [b"NaN", b"Infinity", b"-Infinity"])
def test_non_finite_json_constants_are_refused(constant):
    with pytest.raises(ValueError, match="non-finite"):
        load_json_bytes(b'{"x": ' + constant + b"}")


def test_repeated_csv_header_is_refused():
    data = b"person_id,ssi_ten_twenty,ssi_ten_twenty\n1,0,100\n"
    with pytest.raises(ValueError, match="repeated columns"):
        read_csv_bytes(data)


@pytest.mark.parametrize(
    "data", [b"a,b\n1,2,3\n", b"a,b\n1\n", b"\n1,2\n", b"a, \n1,2\n"]
)
def test_ragged_rows_and_blank_headers_are_refused(data):
    with pytest.raises(ValueError):
        read_csv_bytes(data)


def test_quoted_commas_are_one_field():
    assert check_csv_shape('a,b\n"x,y",2\n') == ["a", "b"]


def test_floats_round_trip_exactly():
    # pandas' default parser reads these one ulp off; G2 and G5 are strict.
    values = [10.00000000000013, 490.00000000000637, 0.1 + 0.2]
    text = "w\n" + "\n".join(repr(v) for v in values) + "\n"
    frame = read_csv_bytes(gzip.compress(text.encode()))
    assert frame["w"].tolist() == values


def test_options_pass_through():
    frame = read_csv_bytes(b"a,b\n1,2\n", usecols=["b"])
    assert list(frame.columns) == ["b"]
