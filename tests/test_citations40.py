"""Source binding checks using synthetic examples, with no model access."""

from decimal import Decimal

import pytest

from research.accuracy import citations40, verify


def claim(text, **extra):
    return {
        "id": "Q",
        "status": "supported",
        "origin": "model",
        "evidence_ids": ["row"],
        "text": text,
        **extra,
    }


def test_units_preserve_decimals_and_leave_identifiers_intact():
    text = "Test V3s, latency 14.08ms < 15.79ms at 1.34x, 4GB, 0.4pp."
    normalized = citations40.normalize_units(text)
    assert "V3s" in normalized
    assert verify.quantities(normalized) == [
        (Decimal(x), False) for x in ("14.08", "15.79", "1.34", "4", "0.4")
    ]
    assert citations40.normalize_units(normalized) == normalized


@pytest.mark.parametrize(
    "text", ["Alpha dataset", "The dataset Alpha.", "Alpha 是一个数据集。"]
)
def test_require_contradiction_from_cited_authority(text):
    item = claim(text)
    card = {"id": "row", "kind": "text", "text": "Alpha is an algorithm."}
    [rejected], audit = citations40.guard([item], [card])
    assert rejected["status"] == "insufficient"
    assert audit[0]["conflicts"][0]["sources"] == ["row"]
    unknown = card | {"text": "The score for Alpha was excellent."}
    assert citations40.guard([item], [unknown, card | {"id": "other"}]) == ([item], [])


def test_unknown_type_and_synonyms_do_not_reverse_review_or_change_computation():
    card = {"id": "row", "kind": "text", "text": "Alpha is an algorithm."}
    items = [
        claim("The Alpha method uses an external library."),
        claim("The Beta dataset is small."),
        claim("Alpha is not a dataset."),
        claim("Alpha dataset", origin="calculation"),
        claim("Alpha dataset", status="conflict"),
    ]
    assert citations40.guard(items, [card]) == (items, [])


def test_physical_header_requires_version_page_paper_order_and_coordinates():
    table = {
        "id": "row",
        "paper_id": "a",
        "page": 4,
        "kind": "table",
        "observations": [
            {"column_headers": [{"bbox": [0.2, 0.1, 0.3, 0.2], "text": "Alpha"}]},
            {"column_headers": [{"bbox": [0.5, 0.1, 0.6, 0.2], "text": "Beta"}]},
        ],
    }
    transcript = {
        "id": "header",
        "paper_id": "a",
        "page": 4,
        "kind": "text",
        "text": "Method Alpha Beta",
        "bbox": [0.1, 0.1, 0.6, 0.2],
    }
    item = claim("The Beta dataset.")
    for change in [
        {"version": 2},
        {"page": 3},
        {"paper_id": "b"},
        {"text": "Method Beta Alpha"},
        {"bbox": [0.1, 0.1, 0.5, 0.2]},
    ]:
        assert citations40.guard([item], [table, transcript | change]) == ([item], [])
    [rejected], audit = citations40.guard([item], [table, transcript])
    assert rejected["status"] == "insufficient"
    assert audit[0]["conflicts"][0]["sources"] == ["header"]
    assert rejected["evidence_ids"] == item["evidence_ids"]


def test_wrong_sibling_requires_a_distinctive_copy_and_no_bound_corroboration():
    card = {
        "id": "row",
        "kind": "text",
        "text": "(i) Alpha. Performance was stable. (ii) Beta. Few labels caused severe accuracy loss.",
    }
    item = claim("On the Alpha dataset, few labels caused severe accuracy loss.")
    _, audit = citations40.guard([item], [card])
    assert audit[0]["conflicts"][0]["section"] == "Beta"
    correct = claim("On the Alpha dataset, performance held steady with fewer labels.")
    assert citations40.guard([correct], [card]) == ([correct], [])
    other = {
        "id": "source",
        "kind": "text",
        "text": "For Alpha, few labels caused severe accuracy loss.",
    }
    bound = item | {"evidence_ids": ["row", "source"]}
    assert citations40.guard([bound], [card, other]) == ([bound], [])
    assert citations40.guard([item], [card, other])[1]
