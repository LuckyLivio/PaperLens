"""Study coverage and measurement checks on small, synthetic source fragments."""

from research.accuracy import claims, context, targeted40, verify
from research.documents import card


def source(pid, text):
    return card(pid, text, 2, [0.12, 0.2, 0.76, 0.4], "text")


def test_measurement_premise_preserves_all_numbers_and_scopes():
    first = "The urban sample rose to 7.2 percent in 2020."
    other = "The rural estimate for 2020 was 4.2 percent."
    item = {"text": "In 2020 the urban value was 7.2%.", "kind": "reported"}
    a = source("A", first + " " + other)
    assert targeted40.measurement_window([a], item) == first
    assert targeted40.measurement_window([a, source("B", other)], item) is None
    absent = item | {"text": "In 2021 the urban value was 7.2%."}
    assert targeted40.measurement_window([a], absent) is None
    assert verify.flags(absent, [a], [{"id": "A", "title": "Report"}])["hard"]
    assert targeted40.measurement_window([a], item | {"kind": "joint"}) is None


def test_paired_claim_requires_real_source_and_fresh_review():
    papers = [{"id": name, "title": "Trial " + name} for name in "ABC"]
    cards = [source("A", f"The treatment had effect in region {i}.") for i in range(4)]
    cards += [
        source("B", "The treatment was effective."),
        source("C", "The treatment failed."),
    ]
    ctx = context.Context(
        papers, cards, {"facets": [{"id": "D" + p, "papers": [p]} for p in "ABC"]}
    )
    item = claims.bind(
        "question",
        papers,
        "The treatments had different effects.",
        cards[:5],
        kind="difference",
        writer="local",
        status="SUPPORTED",
        dimensions=["DA", "DB", "DC"],
    )
    same, edits = targeted40.balance(ctx, [item])
    assert same == [item] and not edits
    last = claims.bind(
        "question",
        papers,
        cards[-1]["text"],
        [cards[-1]],
        writer="local",
        dimensions=["DC"],
    )
    output, edits = targeted40.balance(ctx, [item, last])
    assert len(edits) == 1 and edits[0]["before"] == item["id"]
    assert set(output[0]["dependencies"]) == set("ABC")
    assert len(output[0]["evidence_ids"]) == 5
    assert output[0]["status"] == "insufficient"
    assert output[0]["text"] == item["text"]
    assert output[1] == last
