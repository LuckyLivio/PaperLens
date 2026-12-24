"""Boundary checks for the opt-in evidence and verification paths."""

from types import SimpleNamespace

from research.accuracy import (
    axes40,
    claims,
    context,
    coverage,
    paragraphs,
    policy,
    verify,
)
from research.documents import card


def test_parent_offsets_preserve_long_sentences_and_abbreviations():
    text = "Results in Fig. 4 confirm the trend. " + "One complete sentence. " * 70
    parts = [text[a:b] for a, b in paragraphs.split(text, 80)]
    assert "".join(parts) == text
    assert "Fig. 4" in parts[0]
    assert all(p.endswith(". ") for p in parts)


def test_factor_dates_only_when_controls_match():
    assert axes40.variants(["1992 flow", "1998 flow"], "1992 to 1998") == [
        "1992",
        "1998",
    ]
    assert axes40.variants(["1992 wet", "1998 dry"], "1992 to 1998") == [
        "1992 wet",
        "1998 dry",
    ]
    assert axes40.variants(["1992 flow", "1998 flow"], "1998") == [
        "1992 flow",
        "1998 flow",
    ]
    assert axes40.metric_matches("Copper flux", "Copper", ["1992 flux", "mg"])
    assert not axes40.metric_matches("Copper flow", "Copper", ["1992 flux", "mg"])
    assert not axes40.metric_matches("Copper flux 1998", "Copper", ["1992 flux", "mg"])


def test_facet_reserve_and_study_identity():
    rows = [card("A", t) for t in ("Method", "Result", "Caveat")] + [
        card("B", "Result")
    ]
    local = {"D1": [rows[0]["id"]], "D2": [rows[3]["id"]]}
    ranking = SimpleNamespace(
        rows=rows,
        orders={"reranked": [0, 1, 2, 3]},
        provenance={"by_facet": local},
        scores={"reranked": [1, 0.8, 0.7, 0.5]},
    )
    plan = {"facets": [{"id": "D1"}, {"id": "D2"}]}
    chosen = coverage.select(ranking, plan, 3)
    assert [e["paper_id"] for e in chosen] == ["A", "B", "A"]
    assert chosen[1]["facets"] == ["D2"]


def test_subset_vote_requires_new_review_and_preserves_dependency_set():
    docs = [{"id": p, "title": p} for p in ("A", "B")]
    sources = [
        card("A", "Latency was 8.39 ms."),
        card("A", "Performance was recorded."),
        card("B", "More data."),
    ]
    ctx = context.Context(docs, sources, {"matrix40": True})
    vote = {"status": "SUPPORTED", "issue": "none", "evidence": ["E1"], "repair": ""}
    for n in (2, 3):
        item = claims.bind("Latency?", docs, "Latency was 8.39ms.", sources[:n])
        block = {"current": [f"E{i + 1}" for i in range(n)], "alternatives": []}
        original, proposed = verify.validate(vote, item, ctx, block, True)
        assert original["status"] != "supported"
        if n == 2:
            assert proposed["status"] != "supported" and proposed["evidence_ids"] == [
                sources[0]["id"]
            ]
        else:
            assert proposed is None


def test_implicit_and_explicit_legacy_profiles_remain_replayable():
    assert (
        policy.selected({"accuracy_profile": policy.PROGRAM_V4}).revision
        == "accuracy-31d"
    )
    assert (
        policy.selected(
            {"profile26": policy.Policy(revision=policy.PREVIOUS).payload()}
        ).revision
        == "accuracy-30a"
    )
    assert (
        policy.selected({"accuracy_profile": "accuracy-40a"}).revision == policy.MATRIX
    )
