"""Independent examples for physically grounded contrasts."""

import pytest

from research.accuracy.arithmetic import Unavailable
from research.accuracy.conditions40 import method_axis, percent_axis, percent_scale
from research.accuracy.values import Entry


def _entry(number, caption, column, row="Sensor", unit="", c=0):
    cell = {
        "column": column,
        "row": row,
        "unit": unit,
        "number_text": "25",
        "column_headers": [{"text": column}],
        "r": 1,
        "c": c,
    }
    return Entry(
        {
            "table_number": number,
            "table_id": f"t{number}",
            "paper_id": "doc",
            "observations": [cell],
            "caption": caption,
            "page": 2,
        },
        cell,
        1.0,
        [],
    )


def test_condition_is_not_a_metric():
    a, b = [
        _entry(1, "Detection rates by season.", name, c=c)
        for c, name in enumerate(("Winter %", "Spring %"))
    ]
    percent_scale({"cells": [a.cell, b.cell]})
    pp = {"op": "percentage_points"}
    q = "Detection rates in percentage points for Sensor. Subtract spring from winter."
    assert percent_axis(q, [a, b], "Winter %", pp)["variants"] == ["winter", "spring"]
    with pytest.raises(Unavailable):
        percent_axis(q, [b, a], "Winter %", pp)
    assert not percent_axis(q, [a, b], "Accuracy", pp)
    b.cell["row"] = "Other"
    assert not percent_axis(q, [a, b], "Winter %", pp)


def test_table_baseline_requires_identical_axes_and_explicit_order():
    a, b = [
        _entry(n, method + "-based signal detection.", "Recall")
        for n, method in [(7, "Phase"), (3, "Time")]
    ]
    op = {"op": "relative_change"}
    rows = [a.view, b.view]
    q = "What is the relative change in Sensor Recall for the method in Table 7 relative to Table 3?"
    assert method_axis(q, [a, b], op, rows)["baseline_table"] == "3"
    with pytest.raises(Unavailable):
        method_axis(q, [b, a], op, rows)
    assert not method_axis(q, [a, b], op, rows + [b.view | {"table_id": "duplicate"}])
    b.cell["unit"] = "%"
    assert not method_axis(q, [a, b], op, rows)
