from types import SimpleNamespace

import pytest

from eval26.numeric_alignment import shared_setting


def entry(row, col="Scene15", table="t1", position=1, controls=()):
    return SimpleNamespace(
        id=row,
        paper="paper",
        view={"table_id": table, "page": 8},
        cell={
            "row_headers": [{"text": row}],
            "column_headers": [{"text": col}],
            "c": position,
            "r": 1,
        },
        context=list(controls),
    )


def align(other, topic="Compare Alpha and Beta on Scene15", first=None):
    return shared_setting(
        topic,
        [first or entry("Alpha"), other],
        [
            {"metric": "runtime", "setting": "Alpha on Scene15"},
            {"metric": "runtime", "setting": "Beta on Scene15"},
        ],
    )


def test_aligns_explicit_methods_with_same_physical_context():
    assert align(entry("Beta")) == "on scene15"


@pytest.mark.parametrize(
    "other",
    [
        entry("Beta", table="t2"),
        entry("Beta", col="Caltech7"),
        entry("Beta", position=2),
        entry("Beta", controls=[{"column": "Steps", "value": "50"}]),
    ],
)
def test_does_not_merge_different_physical_conditions(other):
    assert align(other) is None


def test_does_not_infer_a_comparison_the_question_did_not_request():
    assert align(entry("Beta"), "What is Alpha runtime on Scene15?") is None
