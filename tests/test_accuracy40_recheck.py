"""Selection of citations for independent re-verification, with no real papers."""

import pytest

from research.accuracy import claims, context, reader, recheck40, verify
from research.documents import card

PAPERS = [{"id": x, "title": x} for x in "AB"]


def test_date_order_and_unrelated_value():
    src = "The session ran from June 19, 2009 until 4 August 2010. It lasted 9 h."
    item = {"text": "从2009年6月19日到2010年8月4日，共9 h", "kind": "reported"}
    cards = [card("A", src, 1)]
    assert not verify.flags(item, cards, PAPERS, recheck=True)["hard"]
    item["text"] = "从2009年6月4日到2010年8月19日，共9 h"
    assert "date" in verify.flags(item, cards, PAPERS, recheck=True)["hard"]
    item["text"] = "于2009年6月19日开展，共10 h"
    assert "quantity" in verify.flags(item, cards, PAPERS, recheck=True)["hard"]


def test_numeric_repair_does_not_inherit_a_vote():
    other = card("A", "The total rainfall was 12 mm.", 1, kind="text")
    detail = card(
        "A", "At high altitude, total rainfall reached 14 mm in 2020.", 2, kind="text"
    )
    ctx = context.Context(PAPERS, [other, detail], {"recheck40": True})
    item = claims.bind(
        "How much?", PAPERS, "Rainfall reached 14 mm in 2020.", [other, detail]
    )
    vote = {
        "status": "PARTIALLY_SUPPORTED",
        "issue": "quantity",
        "repair": item["text"],
        "evidence": ["E1", "E2"],
    }
    initial, edit = verify.validate(
        vote, item, ctx, {"current": vote["evidence"], "alternatives": []}, True
    )
    assert initial["status"] == edit["status"] == "insufficient"
    assert edit["evidence_ids"] == [detail["id"]]
    assert recheck40.unique_measurement([detail, detail], item) is None
    assert (
        recheck40.unique_measurement([other | {"paper_id": "B"}, detail], item) is None
    )


def test_comparison_adds_only_supported_same_aspect_qualifier():
    x, y, z = [
        card(p, text, 1)
        for p, text in [
            ("A", "A used RNA."),
            ("B", "B used DNA."),
            ("B", "B used mitochondrial DNA."),
        ]
    ]
    ctx = context.Context(PAPERS, [x, y, z], {})
    item = claims.bind(
        "Compare",
        PAPERS,
        "A used RNA but B used mitochondrial DNA.",
        [x, y],
        kind="difference",
        dimensions=["D1", "D2"],
    )
    sibling = claims.bind("Compare", PAPERS, z["text"], [z], dimensions=["D2"])
    assert recheck40.bridge(item, [sibling], ctx) == item
    sibling = claims.verdict(sibling, "SUPPORTED", "ok")
    new = recheck40.bridge(item, [sibling], ctx)
    assert new["evidence_ids"] == [x["id"], y["id"], z["id"]]
    assert new["status"] == "insufficient"
    assert recheck40.bridge(item, [sibling | {"dimension_ids": ["D4"]}], ctx) == item


def test_compatibility_characters_must_agree_with_declared_citations():
    a = card("A", "A result.", 2)
    ctx = context.Context(PAPERS, [a], {"focus40": True, "targeted40": True})
    obj = {"kind": "reported", "aspects": [], "condition": "", "evidence": ["E1"]}
    drafts = [obj | {"text": "A result.［Ｅ１］"}, obj | {"text": "Other.［E2］"}]
    result = reader.assemble(
        {"claims": drafts, "missing": []}, "Question", ctx, "local"
    )
    assert len(result["invalid"]) == 1
    assert [x["text"] for x in result["drafts"]] == ["A result."]
    with pytest.raises(ValueError):
        claims.bind("Question", PAPERS, "Text ［E2］", [a])
