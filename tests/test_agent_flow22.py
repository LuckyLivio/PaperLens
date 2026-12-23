"""Analysis does not use model output to construct reference labels."""

from eval22.flow_report import delta, failure_order


def test_first_failure_uses_direct_reference_provenance():
    q = dict(id="test", domain="d", kind="fact", refs=[dict(page=i, paper_id=str(i)) for i in range(5)])
    rows = list(failure_order(q, {1, 2, 3, 4}, {2, 3, 4}, {3}, {4}))
    assert [r["first_break"] for r in rows] == ["retrieval", "selection", "writing", "verification", "linked"]
    assert rows[4]["draft"] == 0 and rows[4]["final"] == 1


def test_round_costs_and_lost_references():
    a = dict(
        insights=[dict(id="fact", status="supported", text="first")],
        evidence=[dict(id="c1")],
        seconds=1,
        metrics=dict(counts=dict(retrieved=2), hits=dict(cited=[1, 2]), complete=1),
    )
    b = dict(
        id="sample",
        insights=[dict(id="fact", status="supported", text="second")],
        evidence=[dict(id="c1"), dict(id="c2")],
        seconds=3,
        budget=dict(tokens=110),
        rounds=[dict(tokens=70, covered=1), dict(tokens=110, covered=2)],
        metrics=dict(counts=dict(retrieved=3), hits=dict(cited=[2]), complete=0),
    )
    row = delta(a, b)
    assert row["tokens_extra"] == 40 and row["retrieval_diff"] == 1
    assert row["new_targets"] == 0 and row["lost_targets"] == 1
    assert row["additional_ids"] == "c2" and row["complete_diff"] == -1


def test_masked_review_keeps_empty_responses_in_denominator():
    import pytest

    from eval22.semantic_audit import result

    inputs = [dict(case="a", items=[1, 2]), dict(case="b", items=[])]
    pair = {"a": ["sample1", "arm"], "b": ["sample2", "arm"]}
    decisions = [
        dict(
            case="a",
            judgments=[
                dict(status="partial", relevant=True, reason="missing condition"),
                dict(status="supported", relevant=False, reason="background"),
            ],
        ),
        dict(case="b", judgments=[]),
    ]
    counts = result(inputs, decisions, pair)["totals"]["arm"]
    assert counts["empty"] == 1 and counts["n"] == 2
    assert counts["supported"] == counts["relevant"] == 1 and counts["both"] == 0
    with pytest.raises(ValueError):
        result(inputs, decisions[:1], pair)


def test_identical_blocks_on_same_page_have_distinct_stable_ids(tmp_path):
    import json

    from eval22.sealed import build_pool
    path = tmp_path / "pool.jsonl"
    block = {"page": 1, "kind": "text", "text": "Repeated caption text."}
    paper = {"id": "p", "title": "Paper", "blocks": [block, block]}
    path.write_text(json.dumps(paper) + "\n", encoding="utf8")
    first = build_pool(path)
    assert first == build_pool(path)
    left, right = first[1]
    assert left["text"] == right["text"] and left["id"] != right["id"]
