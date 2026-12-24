"""Literal fallback must never override an adverse vote on the quotation."""

from contextlib import nullcontext

from research.accuracy import claims, context, quote40
from research.documents import card


def test_quotation_requires_unique_local_support_and_a_new_verdict(monkeypatch):
    intro = "The analysis used only the original field observations."
    line = "The authors excluded early measurements to avoid seasonal bias."
    papers = [{"id": "p", "title": "Testing for bias"}]
    source = card(
        "p",
        intro + " " + line,
        2,
        [0.1, 0.1, 0.7, 0.3],
        "text",
        source_format="paragraph40",
    )
    ctx = context.Context(papers, [source], {})
    old = claims.bind(
        "Why did they exclude early measurements?",
        papers,
        "Early measurements could introduce seasonal bias.",
        [source],
        dimensions=["D1"],
    )
    old.update(
        vote="SUPPORTED", issue="none", checks={"hard": []}, nli_contradiction=0.95
    )
    assert not quote40.select([old], ctx, set())
    assert not quote40.extract(old, source | {"text": line}, set())
    assert not quote40.extract(
        old, source | {"text": source["text"] + " " + line}, set()
    )
    assert not quote40.extract(old, source, quote40.anchors(line))
    monkeypatch.setattr(quote40.pipeline, "local", lambda *_: nullcontext(None))
    monkeypatch.setattr(
        quote40.verify,
        "inspect",
        lambda *args, **kw: {
            "items": [claims.verdict(args[2][0], "SUPPORTED", "test")]
        },
    )

    def run(score):
        def judge(items, sources, papers):
            return [items[0] | {"nli": score}]

        monkeypatch.setattr(quote40.pipeline, "independent", judge)
        return quote40.retry([old], ctx, None, [], approved={old["id"]})

    failed, log = run(0.2)
    assert not log["accepted"] and failed == [old]
    [fresh], log = run(0.96)
    assert log["accepted"] and fresh["origin"] == "extract"
    assert fresh["text"] == f"“{line}”" and fresh["supporting_quote"] == line
    assert fresh["id"] != old["id"] and fresh["repaired_from"] == old["id"]
    assert claims.intact(fresh, {source["id"]: source}, papers)
