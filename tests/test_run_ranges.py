"""The same engine values must be refused before and after sealing."""

import math

import pandas as pd
import pytest

from ssi_asset_limits import gate, publish, run_receipt
from ssi_asset_limits import microcosm_run as runner
from tests import test_gate

gate_inputs = test_gate.inputs


def scenarios(*names):
    return [f"{name}_{key}" for name in names for key in runner.SCENARIOS]


FLAGS = scenarios(*runner.DIAGNOSTIC_FLAGS, *runner.MARITAL_FLAGS)
NEGATIVE = math.nextafter(0.0, -math.inf)
ABOVE_ONE = math.nextafter(1.0, math.inf)
BINARY = (0.5, NEGATIVE, ABOVE_ONE)
SIGNED = (-math.inf, math.inf)
# Each case checks one bad cell at a time, including every scenario.
CASES = [
    ("persons", ["person_weight", "age", *scenarios("ssi")], (NEGATIVE,)),
    ("persons", ["ssi_countable_resources"], (NEGATIVE,)),
    ("persons", scenarios("in_poverty", "in_deep_poverty"), BINARY),
    ("households", ["household_weight", *scenarios("snap")], (NEGATIVE,)),
    ("households", scenarios("household_net_income", "income_tax"), SIGNED),
    ("persons_diagnostics", FLAGS, (NEGATIVE, ABOVE_ONE)),
    ("persons_diagnostics", [f"{name}_january" for name in FLAGS], BINARY),
    ("persons_diagnostics", scenarios("ssi_amount_if_eligible"), (NEGATIVE,)),
    (
        "persons_diagnostics",
        scenarios(
            "ssi_countable_income",
            "ssi_income_deemed_from_ineligible_spouse",
            "ssi_marital_earned_income",
            "ssi_marital_unearned_income",
        ),
        SIGNED,
    ),
]


@pytest.fixture
def tables(gate_inputs):
    """Complete the gate fixture with controls at every inclusive bound."""
    run, _, _ = gate_inputs
    frames = {
        name: pd.read_csv(run / f"{name}.csv.gz")
        for name in runner.WORKER_TABLES
    }
    for name, columns, invalid in CASES:
        frame = frames[name]
        for column in columns:
            if column not in frame:
                frame[column] = 0.0
            frame[column] = frame[column].astype(float)
            frame.loc[5, column] = -1 if invalid == SIGNED else 0
            if ABOVE_ONE in invalid:
                frame.loc[6, column] = 1
            if column in FLAGS:
                frame.loc[4, column] = 0.5
    runner.write_tables(run, frames)
    run_receipt.write_receipt(run)
    return frames


def test_run_value_bounds_pass(gate_inputs, tables, tmp_path):
    assert gate.evaluate_gate(*gate_inputs)["passed"]
    publish.publish(gate_inputs[0], tmp_path / "app")


@pytest.mark.parametrize("stage", ["assembly", "gate", "publisher"])
@pytest.mark.parametrize(
    "table,columns,invalid", CASES, ids=[cols[0] for _, cols, _ in CASES]
)
def test_run_value_ranges(
    gate_inputs, tables, tmp_path, table, columns, invalid, stage
):
    run, _, _ = gate_inputs
    for column in columns:
        for value in invalid:
            changed = tables[table].copy()
            changed.loc[6, column] = value
            if stage == "assembly":
                with pytest.raises(ValueError, match=column):
                    runner.write_tables(run, {**tables, table: changed})
                continue

            # Model a run sealed by a previous version. The receipt matches
            # the malformed data, so only value checks can reject it.
            changed.to_csv(run / f"{table}.csv.gz", index=False)
            run_receipt.write_receipt(run)
            with pytest.raises(ValueError, match=column):
                if stage == "gate":
                    gate.evaluate_gate(*gate_inputs)
                else:
                    publish.publish(run, tmp_path / "app")
