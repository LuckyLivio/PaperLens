"""Competing captions and nonnumeric requests without a reader or file access."""

from types import SimpleNamespace

import pytest

from research.accuracy import pairs40


def bands():
    a = (5, 55, 150, 95)
    b = (5, 140, 150, 204)
    upper = SimpleNamespace(rect=(10, 20, 100, 28))
    lower = SimpleNamespace(rect=(10, 110, 100, 118))

    def candidate(title, number, area, distance):
        return SimpleNamespace(
            title=title, number=number, area=area, distance=distance, sections=[]
        )

    return [
        candidate(upper, "1", a, 27),
        candidate(lower, "2", a, 15),
        candidate(lower, "2", b, 22),
    ]


def test_competing_captions_require_a_complete_assignment():
    rows = bands()
    assert pairs40.resolve(rows) == [rows[0], rows[2]]
    assert pairs40.resolve(rows[:2]) == rows[:2]
    rows[0].sections = ["panel"]
    assert pairs40.resolve(rows) == rows


@pytest.mark.parametrize(
    "form,target,kind",
    [
        ("labels", "sites", "fact"),
        ("labels", "unmentioned", "measurement"),
        ("quantities", "sites", "measurement"),
        ("mixed", "sites", "measurement"),
    ],
)
def test_a_name_must_be_explicit_and_exclusive(monkeypatch, form, target, kind):
    monkeypatch.setattr(
        pairs40.req, "complete", lambda *_: {"form": form, "target": target}
    )
    query = "Which sites were monitored?"
    plan = {"kind": "measurement"}
    pairs40.check_form(None, query, plan)
    assert plan["kind"] == kind
    plan = {"kind": "calculation"}
    pairs40.check_form(None, query, plan)
    assert plan == {"kind": "calculation"}
