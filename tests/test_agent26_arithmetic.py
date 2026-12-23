from dataclasses import replace
from decimal import Decimal

import pytest

from research.accuracy.arithmetic import (
    Observation,
    Unavailable,
    calculate,
    decimal,
    unit,
)


def pair(a="87.43", b="80.22", u="%"):
    x = Observation("c1", a, u, "F1", "Test / matched, 100 runs", "p1", "t1-r1-c1")
    return [x, replace(x, key="c2", number=b, paper_id="p2", evidence_id="t4-r2-c1")]


def test_percent_distinction_and_negative_direction():
    assert calculate("subtract", pair())["unit"] == "pp"
    assert calculate("percentage_points", pair())["result"] == "7.21"
    assert calculate("relative_change", pair(), digits=2)["result"] == "8.99"
    assert calculate("relative_change", pair(), digits=2)["unit"] == "%"
    assert (
        calculate("absolute_improvement", pair(), lower_is_better=True)["result"]
        == "-7.21"
    )
    assert (
        calculate("relative_improvement", pair(), digits=1, lower_is_better=True)[
            "result"
        ]
        == "-9.0"
    )
    with pytest.raises(Unavailable):
        calculate("subtract", pair(), output_unit="%")
    with pytest.raises(Unavailable):
        calculate("percentage_points", pair(u=""))


def test_mixed_source_units_and_conversion():
    data = pair("1.75", "320", "s")
    data[1] = replace(data[1], unit="milliseconds")
    out = calculate("subtract", data, output_unit="ms")
    assert out["result"] == "1430" and out["unit"] == "ms"
    assert out["inputs"][1]["source"] == data[1].evidence_id
    assert (
        calculate(
            "convert", [replace(data[0], number="1", unit="GiB")], output_unit="MB"
        )["result"]
        == "1073.741824"
    )
    assert unit("μs") == unit("µs")
    assert calculate("divide", data, digits=3)["result"] == "5.469"
    with pytest.raises(Unavailable):
        calculate("divide", [data[0], replace(data[1], unit="kW")])


@pytest.mark.parametrize(
    ("op", "expected"),
    [
        ("add", "12"),
        ("subtract", "-4"),
        ("mean", "6"),
        ("minimum", "4"),
        ("maximum", "8"),
        ("percentage", "50"),
        ("multiply", "32"),
        ("divide", "0.5"),
        ("absolute_change", "-4"),
    ],
)
def test_operators(op, expected):
    assert calculate(op, pair("4", "8", ""))["result"] == expected


def test_ties_rounding_zero_and_dimensional_product():
    x, y = pair("0.005", "0.000", "ms")
    z = replace(x, key="c3", evidence_id="t2-r1-c2")
    assert calculate("minimum", [x, y, z])["ties"] == ["c2"]
    assert calculate("rank", [x, y, z])["ranks"] == {"c1": 1, "c2": 3, "c3": 1}
    assert calculate("rank", [x, y, z], lower_is_better=True)["ranks"]["c2"] == 1
    assert calculate("subtract", [y, x], digits=2)["result"] == "-0.01"
    with pytest.raises(Unavailable):
        calculate("relative_change", [x, y])
    with pytest.raises(Unavailable):
        calculate("multiply", [x, y])
    assert calculate("multiply", [x, replace(y, number="2", unit="")])["unit"] == "ms"


@pytest.mark.parametrize(
    "change",
    [
        {"setting": "other corpus"},
        {"metric": "Acc"},
        {"unit": "W"},
        {"number": "?"},
        {"number": "10±1"},
        {"key": "c1"},
        {"evidence_id": ""},
        {"setting": ""},
    ],
)
def test_unsafe_comparison_refused(change):
    x, y = pair()
    with pytest.raises(Unavailable):
        calculate("subtract", [x, replace(y, **change)])


@pytest.mark.parametrize(
    "s",
    ["", "<5", "1e+10000", "1/8", "NaN", "3,3", "1+2", "__import__('os')", False, 1.5],
)
def test_not_a_scalar(s):
    with pytest.raises(Unavailable):
        decimal(s)


def test_decimal_tokens():
    assert decimal("−1,280.122") == Decimal("-1280.122")
    assert decimal("1.02e−3") == Decimal("0.00102")
