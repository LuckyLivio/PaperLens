"""CPU publication checks for paper-scoped matrix cells and supplemental claims."""

import pytest

from research import desk26
from research.accuracy import claims, context, reader, report, targeted40
from research.documents import card

TOPIC = "How many people were included?"
PAPERS = [{"id": pid, "title": "Study " + pid} for pid in ("A", "B")]


def facet(name, papers):
    return {
        "id": name,
        "papers": papers,
        "need": "Sample size",
        "query": "size",
        "condition": "",
    }


def test_study_scopes_do_not_distribute_a_joint_claim_across_all_cells():
    a = card("A", "Ten people participated.", 2, kind="text")
    b = card("B", "Twenty people participated.", 3, kind="text")
    plan = {"facets": [facet("D1", ["A"]), facet("D2", ["B"]), facet("D3", [])]}
    spec = report.attach(TOPIC, plan, {})
    joint = claims.bind(
        TOPIC,
        PAPERS,
        "Study B included more participants than study A.",
        [a, b],
        kind="difference",
        status="SUPPORTED",
        dimensions=["D1", "D2", "D3"],
    )
    items, _ = report.assemble(TOPIC, spec, [joint])
    view = report.materialize(spec, PAPERS, items, [a, b])
    for cell in view["matrix"]["cells"]:
        dim, pid = cell["dimension"], cell["paper_id"]
        if (dim, pid) in {("D1", "B"), ("D2", "A")}:
            assert cell["status"] == "insufficient"
            assert not cell["claim_ids"] and not cell["evidence_ids"]
        else:
            assert cell["status"] == "supported"
            assert cell["claim_ids"] == [joint["id"]]
            assert cell["evidence_ids"] == [(a if pid == "A" else b)["id"]]
    assert view["synthesis"] == joint["text"] + " [P1 · p.2] [P2 · p.3]"
    assert items[0]["evidence_ids"] == [a["id"], b["id"]]


def publish(papers, cards, plan, items, audit):
    state = {
        "settings": {"accuracy_profile": "accuracy-40c"},
        "topic": TOPIC,
        "papers": papers,
        "evidence": cards,
        "slot_plan": report.attach(TOPIC, plan, {}),
        "reuse26": False,
        "rounds": [],
    }
    return desk26.publication(state, items, {"calls": 0, "tokens": 0}, [], 0, [], audit)


@pytest.mark.parametrize("edit", [False, True])
def test_supplement_survives_continuation_binding_and_optional_review_edit(edit):
    papers = PAPERS[:1]
    a = card("A", "The baseline study included", 1, kind="text")
    b = card("A", "ten volunteers in total.", 2, kind="text", continues=[a["id"]])
    plan = {"focus40": True, "facets": [facet("D1", ["A"])]}
    ctx = context.Context(papers, [a, b], plan)
    gap = reader.assemble({"claims": [], "missing": ["D1"]}, TOPIC, ctx, "local")
    patch = claims.bind(TOPIC, papers, "Ten volunteers.", [b], dimensions=["D1"])
    [bound], changes = targeted40.balance(ctx, [patch])
    assert bound["id"] != patch["id"]
    supported = claims.verdict(bound, "SUPPORTED", "checked")
    if edit:
        supported = claims.bind(
            TOPIC,
            papers,
            "The study included ten volunteers.",
            [a, b],
            status="SUPPORTED",
            dimensions=["D1"],
        ) | {"repaired_from": bound["id"]}
    result = publish(
        papers,
        [a, b],
        plan,
        [supported, *gap["gaps"]],
        {"supplement_added": [patch["id"]], "scope_repairs": changes},
    )
    assert result["audit26"]["resolved_gaps"] == [gap["gaps"][0]["id"]]
    assert not result["coverage"]["missing"]
    assert [i["id"] for i in result["insights"]] == [supported["id"]]
    assert result["insights"][0]["bindings"] == supported["bindings"]


@pytest.mark.parametrize("case", ["other_study", "rejected", "stale", "unrelated"])
def test_gap_requires_a_supported_supplement_from_the_requested_study(case):
    plan = {"facets": [facet("D1", ["A"])]}
    source = card("B" if case == "other_study" else "A", "Ten volunteers.", 1)
    item = claims.bind(
        TOPIC,
        PAPERS,
        source["text"],
        [source],
        status="INSUFFICIENT" if case == "rejected" else "SUPPORTED",
        dimensions=["D1"],
    )
    gap = reader.gap(TOPIC, PAPERS, "Sample size", "local") | {"dimension_ids": ["D1"]}
    audit = {"supplement_added": ["other" if case == "unrelated" else item["id"]]}
    evidence = [source | {"version": 2}] if case == "stale" else [source]
    result = publish(PAPERS, evidence, plan, [item, gap], audit)
    assert not result["audit26"]["resolved_gaps"]
    assert result["coverage"]["missing"] == [gap["text"]]
