"""Source identity checks for long-form workbench responses, separate from the closed trial."""

import pytest

from research import live_sources as live
from research import slots, strong_answer, strong_project

PAPERS = [dict(id="a", title="One"), dict(id="b", title="Two")]
CARDS = [
    dict(paper_id="b", id="eb", text="We infer a graph from the signals.", page=3),
    dict(paper_id="a", id="ea", text="Sensor P3 is enabled.", page=7),
]
PLAN = slots.plan("How do the methods work?")


def row(text, eid=1):
    items, _, _ = strong_answer.parse(f"[E{eid}] {text}", CARDS, PAPERS, PLAN)
    return items[0] | dict(status="supported", editor=True)


@pytest.mark.parametrize(
    "text", ["P1 infers the graph.", "P2 infers the graph.", "The graph is used by P15."]
)
def test_library_and_ranked_catalog_must_both_match(text):
    old = row(text)
    checked = live.guard([old], PAPERS, CARDS)[0]
    assert checked["status"] == "insufficient" and checked["ambiguous_source"]
    assert checked["text"] == text and checked["evidence_ids"] == ["eb"] and checked["locator"]
    assert old["status"] == "supported"
    assert text not in strong_project.render(dict(papers=PAPERS, evidence=CARDS, insights=[checked]))


def test_scientific_labels_and_unambiguous_sources():
    rows = [row("The approach enables P3.", 2), row("The authors infer a graph.")]
    assert live.guard(rows, PAPERS, CARDS) == rows
    aligned = row("P1 infers the graph.")
    assert live.guard([aligned], PAPERS[::-1], CARDS) == [aligned]


def test_user_revision_uses_displayed_order(monkeypatch):
    monkeypatch.setattr(live.strong_verify, "validate", lambda plan, items, ev, docs: items)
    good = row("P2 infers the graph.") | dict(edited=True, ambiguous_source=True)
    bad = row("P1 infers the graph.") | dict(edited=True)
    checked = live.validate(PLAN, [good, bad], CARDS, PAPERS)
    assert checked[0]["status"] == "supported" and "ambiguous_source" not in checked[0]
    assert checked[1]["status"] == "insufficient"


def test_checked_snapshot_conforms_to_publication(monkeypatch):
    raw = row("P2 infers the graph.")
    monkeypatch.setattr(strong_project, "check", lambda s: dict(insights=[raw]))
    s = dict(
        strong=dict(status="ready"),
        papers=PAPERS,
        slot_plan=PLAN,
        shortlist=CARDS,
        budget=dict(tokens=36, calls=1),
        rounds=[],
        warnings=[],
    )
    out = live.check(s)
    assert not out["coverage"]["supported"]
    assert out["rounds"][0]["claims"][0]["status"] == "insufficient"
    assert out["gaps"] == [out["insights"][0]["reason"]]
    assert "verification" in live.workflow().get_graph().nodes
    monkeypatch.setattr(
        strong_project, "check", lambda s: dict(insights=[raw | dict(status="insufficient", editor=False)])
    )
    assert any("没有陈述通过核验" in x for x in live.check(s)["warnings"])
