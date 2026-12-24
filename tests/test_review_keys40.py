from research.accuracy.verify import review_keys


def test_echo_requires_a_bijection():
    block = {
        "C1": {"statement": "First result."},
        "C2": {"statement": "Second result."},
    }
    first = {"claim": "First result."}
    second = {"claim": "Second result."}
    assert review_keys(block, [second, first]) == {
        "First result.": "C1",
        "Second result.": "C2",
    }
    for invalid in (
        [first],
        [second, second],
        [second, {"claim": "C1"}],
        [second, {"claim": "first result."}],
        [first, {"claim": []}],
    ):
        assert not review_keys(block, invalid)
    assert not review_keys({"C1": block["C1"], "C2": block["C1"]}, [first, first])
    assert not review_keys(
        {"C1": {"statement": "C2"}, "C2": block["C2"]}, [{"claim": "C2"}, second]
    )


def test_echo_still_needs_the_original_sources(monkeypatch):
    from research.accuracy import verify
    from research.accuracy.context import Context

    cards = [
        {
            "id": str(i),
            "paper_id": "p",
            "kind": "text",
            "text": f"There were {i} outlets.",
        }
        for i in (5, 6)
    ]
    ctx = Context([{"id": "p", "title": "Study"}], cards, {"witness40": True})
    item = {
        "text": cards[0]["text"],
        "kind": "reported",
        "question": "How many?",
        "evidence_ids": ["5"],
    }
    rec = {
        "claim": item["text"],
        "status": "SUPPORTED",
        "issue": "none",
        "evidence": ["E2"],
        "repair": "",
    }
    monkeypatch.setattr(verify.req, "complete", lambda *a: {"reviews": [rec]})

    class Counter:
        context = 16384

        def count(self, messages):
            return 20

    def check():
        return verify.review_batch(Counter(), ctx, [item], repair=False)[0][0]

    assert check()["status"] == "insufficient"
    rec["evidence"] = ["E1"]
    assert check()["status"] == "supported"
    ctx.plan.clear()
    assert check()["status"] == "insufficient"
