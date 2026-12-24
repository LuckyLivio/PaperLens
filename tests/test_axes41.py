"""CPU checks of source labels in the opt-in table compiler."""

from copy import deepcopy

import pytest

from research.accuracy import programs
from tests.test_agent31_programs import PAPERS, choice, entry, op, proposal, together


def run(topic, book, plan, axis=41):
    for e in book.values():
        e.view["axis_version"] = axis
    before = deepcopy((plan, book))
    report = programs.run(topic, PAPERS, book, plan, "cpu", v4=True)
    assert (plan, book) == before
    return report


@pytest.mark.parametrize(
    "tag", ["[V3]", "[V99]", "[V1] [V2]", "[V1,V2]", "[V0]", "[E1]", "[V1] text"]
)
def test_only_one_existing_in_group_coordinate(tag):
    book = together(
        *(
            entry(name, "Runtime", str(i), r=i)
            for i, name in enumerate(["Red", "Blue", "Gray"], 1)
        )
    )
    plan = choice(proposal("Runtime " + tag, [op("subtract", "V2", "V1")]))
    report = run("Blue minus Red runtime", book, plan)
    assert report["issues"] and not report["computed"] and not report["readings"]


@pytest.mark.parametrize(
    "metric,ok",
    [
        ("Copper flux / (Mg yr−1) [V2]", True),
        ("Copper flux / (mg yr−1) [V2]", False),
        ("Copper flux / (Mg yr1) [V2]", False),
        ("Copper flux 2015 / (Mg yr−1) [V2]", False),
        ("Copper loss / (Mg yr−1) [V2]", False),
        ("Tin flux / (Mg yr−1) [V2]", False),
    ],
)
def test_joint_annual_label_keeps_physical_units(metric, ok):
    book = together(
        *(
            entry(
                "Copper",
                (f"{year} flux", "(Mg yr−1)"),
                str(i),
                c=i,
                unit="Mg yr−1",
                caption="Annual totals",
            )
            for i, year in enumerate([2015, 2019], 1)
        )
    )
    plan = choice(proposal(metric, [op("relative_change", "V2", "V1", unit="%")]))
    topic = "Percentage change in Copper flux from 2015 to 2019."
    out = run(topic, book, plan)
    assert out["computed"] == int(ok)
    if ok:
        assert out["insights"][-1]["calculation"]["result"] == "100.00"
        assert "[V" not in out["alignment"]["operations"][0]["metric"]
    assert not run(topic, book, plan, 40)["computed"]


def counts(
    *,
    caption="Number of patients by ward",
    names=("North", "South"),
    row="City",
    unit="",
    verify=True,
):
    book = together(
        entry("City", names[0], "3", unit="", caption=caption),
        entry(row, names[1], "6", unit=unit, caption=caption, c=2),
    )
    lookups = [proposal(n, lookups=[c]) for c, n in zip(book, names)] if verify else []
    return book, choice(
        *lookups, proposal(names[0], [op("divide", "V2", "V1", unit="x")], book)
    )


@pytest.mark.parametrize(
    "settings,question,ok",
    [
        ({}, "How many patients in City? South divided by North.", True),
        (
            {"caption": "Patient counts across wards."},
            "City patient counts, South divided by North.",
            True,
        ),
        (
            {"verify": False},
            "How many patients in City? South divided by North.",
            False,
        ),
        ({"unit": "ms"}, "How many patients in City? South divided by North.", False),
        (
            {"row": "Village"},
            "How many patients in City? South divided by North.",
            False,
        ),
        (
            {"caption": "Number of visits by ward"},
            "How many patients in City? South divided by North.",
            False,
        ),
        (
            {"caption": "Number of patients and visits by ward"},
            "How many patients and visits in City? South divided by North.",
            False,
        ),
        (
            {"names": ("Precision", "Runtime")},
            "How many patients in City? Runtime divided by Precision.",
            False,
        ),
        ({}, "How many patients in City? North divided by South.", False),
        ({}, "How many patients in City in the North and South?", False),
        ({}, "How many patients in City? South divided by East.", False),
    ],
)
def test_single_column_is_not_normally_a_shared_metric(settings, question, ok):
    book, plan = counts(**settings)
    out = run(question, book, plan)
    assert out["computed"] == int(ok)
    if ok:
        assert not out["issues"]
        assert out["insights"][-1]["calculation"]["result"] == "2.00"
        assert not run(question, book, plan, 40)["computed"]
