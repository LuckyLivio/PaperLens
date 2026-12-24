"""Local CPU contracts for document geometry and constrained source codes."""

from research.accuracy import focus40, reader, verify
from research.accuracy.context import Context
from research.documents import card


def test_rejoin_requires_matching_parent_text_and_physical_location():
    parent = card(
        "P", "Two results. Other conditions.", 1, [0, 0.12, 0.48, 0.45], "text"
    )
    chunks = [
        card(
            "P",
            text,
            1,
            parent["bbox"],
            "text",
            paragraph_id=parent["id"],
            parts=2,
            part=i,
            span=[start, start + len(text)],
        )
        for i, (start, text) in enumerate(
            [(0, "Two results."), (13, "Other conditions.")]
        )
    ]
    rows, selected = focus40.parents(chunks, [chunks[1]], {})
    assert rows[0]["id"] == selected[0]["id"] == parent["id"]
    assert selected[0]["text"] == parent["text"]
    chunks[0]["text"] = "Two reviews."
    assert len(focus40.parents(chunks, chunks, {})[0]) == 2


def test_margin_detection_and_sentence_continuation_are_source_scoped():
    rows = [
        card(
            "A",
            f"{n} Proceedings of the Annual Workshop 2018",
            n,
            [0.1, 0.05, 0.9, 0.08],
            "text",
        )
        for n in range(1, 4)
    ]
    other = card("B", rows[0]["text"], 1, rows[0]["bbox"], "text")
    body = card("A", rows[0]["text"], 1, [0.08, 0.2, 0.4, 0.22], "text")
    assert focus40.running_matter(rows + [body, other]) == {r["id"] for r in rows}
    first = card("A", "The predicted effect was not observed", 2, kind="text")
    last = card("A", "after the final correction.", 2, kind="text")
    fig = card("A", "Fig. 3. Comparison of estimates.", 2, kind="text")
    assert focus40.continuations([first, fig, last])[first["id"]] == [last]
    assert not focus40.continuations([first, last | {"paper_id": "B"}])


def test_date_exemption_requires_the_full_linked_title():
    papers = [{"id": "A", "title": "A Survey of Trends 2020: Global edition"}]
    cards = [card("A", "No effects were reported.", 1, kind="text")]
    item = {
        "kind": "reported",
        "text": "The A Survey of Trends 2020 paper reported no effects.",
    }
    assert not verify.flags(item, cards, papers, focus=True)["hard"]
    item["text"] += " The study covered observations in 2021."
    assert "quantity" in verify.flags(item, cards, papers, focus=True)["hard"]
    assert (
        "quantity"
        in verify.flags(
            {"kind": "reported", "text": "Observations from the 2020 study."},
            cards,
            papers,
            focus=True,
        )["hard"]
    )


def test_code_enums_and_punctuation_do_not_allow_rebinding():
    ctx = Context(
        [{"id": "A", "title": "An analysis"}],
        [card("A", "The original evidence.", 1, [0.1, 0.2, 0.45, 0.25], "text")],
        {"focus40": True, "facets": [{"id": "D1"}]},
    )
    props = reader.grounded_schema(list(ctx.book), ["D1"])["properties"]["claims"][
        "items"
    ]["properties"]
    assert props["evidence"]["items"]["enum"] == ["E1"]
    assert props["aspects"]["items"]["enum"] == ["D1"]
    for code, expected in (("E1", 1), ("E2", 0)):
        obj = {
            "claims": [
                {
                    "text": f"这是原文证据（evidence）[{code}].",
                    "kind": "reported",
                    "evidence": ["E1"],
                    "aspects": ["D1"],
                }
            ],
            "missing": [],
        }
        assert len(reader.assemble(obj, "问题", ctx, "local")["drafts"]) == expected
