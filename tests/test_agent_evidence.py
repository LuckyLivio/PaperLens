"""Additional invariants. No held-out benchmark data."""

import pytest
from research.checks import check, contradictions, figures
from research.documents import card
from research.engine import initial, plan
from research.reading import select_quotes
from research.provider import Plan
from research import provider


def test_scoped_planner_cache(monkeypatch):
    calls = []

    def propose(topic):
        calls.append(topic)
        return (
            Plan(queries=["first query", "second query"], facets=["data", "methods"]),
            128,
            "local",
        )

    monkeypatch.setattr(provider, "propose", propose)
    monkeypatch.setattr(provider, "identity", lambda: "local")
    p = dict(topic="Compare retrieval models", papers=[])
    options = dict(model=True, ranker="bm25")
    first = plan(initial(p, options))
    reused = plan(initial(p | first, options))
    assert reused["budget"]["tokens"] == 0
    plan(initial(p | first | dict(topic="Compare other methods"), options))
    plan(initial(p | first, options | dict(full=True)))
    assert len(calls) == 3


@pytest.mark.parametrize(
    "value,verdict",
    [
        ("The method achieves 12.5 ms per query.", "supported"),
        ("The method achieves 12.5 seconds per query.", "conflict"),
        ("The method achieves 12.2 ms per query.", "conflict"),
        ("The method is always the fastest.", "insufficient"),
    ],
)
def test_units(value, verdict):
    row = card("paper", "We use one device. The method achieves 12.5 ms per query.")
    assert check(value, ["a"], {"a": row})[0] == verdict
    assert check(value, ["missing"], {"a": row})[0] == "insufficient"


def test_cross_paper_conflict():
    rows = [card(str(i), f"The MRR on this corpus equals {i}%.") for i in (5, 9)]
    assert contradictions(rows) == {x["id"] for x in rows}
    assert contradictions(rows[:1]) == set()


def test_tables_require_comparable_rows():
    row = card(
        "paper",
        "Table values",
        kind="table",
        cells=[["Method", "F1"], ["A", "3.4"], ["B", "4.1%"]],
        aligned=True,
    )
    papers = [dict(id="paper", title="Report")]
    claims = [dict(status="supported", paper_id="paper", evidence_ids=["text"])]
    assert not figures(papers, [row], claims, [])
    row["cells"][2][1] = "4.1"
    output = figures(papers, [row], claims, [])
    assert [p["value"] for p in output[0]["values"]] == [3.4, 4.1]
    assert not figures(papers, [row], [], [])


def test_dangling_phrase_and_bibliography():
    rows = [
        card("a", text, page=2, kind="text")
        for text in [
            "QA datasets, it also suffers from two weaknesses.",
            "A. Author. 2024. Some Methods of Interest. In Proceedings of a Conference.",
        ]
    ]
    assert not select_quotes("Methods for QA", rows)
