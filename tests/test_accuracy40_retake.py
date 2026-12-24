"""CPU unit tests for bounded rereading. Both inference boundaries use test doubles."""

from __future__ import annotations

import json
from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from research.accuracy import claims
from research.accuracy import retake40 as retake
from research.accuracy.context import Context
from research.documents import card

QUOTE = "The field survey counted twelve nests in spring."
NEW = "The spring field survey counted twelve nests."
OTHER = "The field survey counted twelve nests in autumn."
READ, REVIEW = "answer missing parts", "verify repairs"


@pytest.fixture
def case(monkeypatch):
    papers = [{"id": "a", "title": "Survey A"}, {"id": "b", "title": "Survey B"}]
    cards = [
        card(
            "a",
            "The survey followed marked birds.",
            1,
            [0.1, 0.2, 0.8, 0.4],
            kind="text",
        ),
        card(
            "a", QUOTE + " More visits followed.", 2, [0.1, 0.4, 0.8, 0.5], kind="text"
        ),
        card("b", OTHER, 2, [0.1, 0.4, 0.8, 0.5], kind="text"),
        card("a", "Survey counts in autumn.", 3, kind="table"),
        card("a", "Satellite telemetry monitored migration.", 3, kind="text"),
    ]
    facets = [
        {
            "id": "D1",
            "papers": ["a"],
            "query": "survey nests",
            "need": "Count nests",
            "condition": "spring",
        },
        {
            "id": "D2",
            "papers": ["a"],
            "query": "migration",
            "need": "Describe migration",
        },
    ]
    ctx = Context(
        papers,
        cards,
        {"facets": facets, "matrix40": True, "focus40": True, "recheck40": True},
    )
    old = claims.bind(
        "What did the field survey find?",
        papers,
        "The survey found no nests.",
        [cards[0]],
        dimensions=["D1"],
        writer="test",
    )
    old.update(
        vote="SUPPORTED", issue="none", checks={"hard": []}, nli_contradiction=0.90
    )
    state = SimpleNamespace(
        old=old,
        ctx=ctx,
        calls=[],
        pairs=[],
        proposal={"text": NEW, "quote": QUOTE, "evidence": "E2"},
        review={
            "claim": "C1",
            "status": "SUPPORTED",
            "issue": "none",
            "evidence": ["E2"],
            "repair": "",
        },
        scores=(0.02, 0.94, 0.04),
    )

    def generate(messages, *, stage, **kwargs):
        state.calls.append((stage, messages[-1]["content"]))
        assert stage in (READ, REVIEW)
        response = state.proposal if stage == READ else {"reviews": [state.review]}
        if isinstance(response, Exception):
            raise response
        return json.dumps(response)

    def predict(pairs, *, cross_language):
        if not pairs:
            return []
        state.pairs.extend(pairs)
        if isinstance(state.scores, Exception):
            raise state.scores
        return [state.scores] * len(pairs)

    client = SimpleNamespace(
        name="unit-test", generate=generate, count=lambda _: 10, context=8192
    )
    state.local = Mock(side_effect=lambda *_: nullcontext(client))
    monkeypatch.setattr(retake.pipeline, "local", state.local)
    monkeypatch.setattr(retake.pipeline.ranking, "gpu", nullcontext())
    monkeypatch.setattr(retake.verify.entailment, "predict", predict)
    return state


def unchanged(case, items=None):
    if items is None:
        items = [case.old]
    before = deepcopy(items)
    out, log = retake.retry(items, case.ctx, None, [])
    assert out == items == before
    assert log is None or log["accepted"] is False
    return log


def bound(case, text, code, dimension, *, supported=False):
    item = claims.bind(
        case.old["question"],
        case.ctx.papers,
        text,
        [case.ctx.book[code]],
        dimensions=[dimension],
        writer="test",
        status="SUPPORTED" if supported else "INSUFFICIENT",
    )
    if not supported:
        item.update(
            vote="SUPPORTED", issue="none", checks={"hard": []}, nli_contradiction=0.92
        )
    return item


@pytest.mark.parametrize(
    "patch",
    [
        {"status": "supported"},
        {"kind": "calculation"},
        {"kind": "joint"},
        {"vote": "INSUFFICIENT"},
        {"issue": "setting"},
        {"checks": {"hard": ["quantity"]}},
        {"nli_contradiction": 0.899},
        {"nli_contradiction": None},
        {"dependencies": ["a", "b"]},
        {"dependencies": ["b"]},
        {"dimension_ids": ["D1", "D2"]},
        {"dimension_ids": ["unknown"]},
    ],
)
def test_ineligible_does_not_start_reader(case, patch):
    assert unchanged(case, [case.old | patch]) is None
    case.local.assert_not_called()


def test_already_covered_in_same_paper(case):
    supported = bound(case, QUOTE, "E2", "D1", supported=True)
    assert unchanged(case, [case.old, supported]) is None
    case.local.assert_not_called()


@pytest.mark.parametrize("kind", ["missing", "foreign", "empty", "mixed"])
def test_stale_original_source_never_reaches_reader(case, kind):
    if kind == "missing":
        del case.ctx.codes[case.old["evidence_id"]]
    elif kind == "foreign":
        case.ctx.codes[case.old["evidence_id"]] = "E3"
    elif kind == "mixed":
        case.old["evidence_ids"].append(case.ctx.book["E3"]["id"])
    else:
        case.old["evidence_ids"].clear()
    log = unchanged(case)
    assert log["sources"] == []
    case.local.assert_not_called()


@pytest.mark.parametrize("field", ["bbox", "supporting_quote", "version"])
def test_recheck_does_not_accept_damaged_binding(case, monkeypatch, field):
    independent = retake.pipeline.independent

    def invalidate(*args, **kwargs):
        [item] = independent(*args, **kwargs)
        changed = {"bbox": [0, 0, 1, 1], "supporting_quote": OTHER, "version": 2}
        return [item | {"bindings": [item["bindings"][0] | {field: changed[field]}]}]

    monkeypatch.setattr(retake.pipeline, "independent", invalidate)
    log = unchanged(case)
    assert log["rechecked"]["status"] == "supported"
    assert log["rechecked"]["nli"] == 0.94
    assert not claims.intact(
        log["rechecked"], {x["id"]: x for x in case.ctx.cards}, case.ctx.papers
    )


@pytest.mark.parametrize(
    "patch",
    [
        {"evidence": "E99"},
        {"evidence": "E3", "quote": OTHER},
        {"evidence": "E4"},
        {"quote": OTHER},
        {"quote": "The survey counted many more nests in spring."},
        {"quote": "nests"},
        {"quote": None},
        {"text": "The survey found 37 nests."},
        {"text": "The survey found no nests."},
        {"text": "调查记录了鸟巢。"},
    ],
)
def test_refuse_fabricated_incomplete_or_swapped_sources(case, patch):
    case.proposal.update(patch)
    log = unchanged(case)
    assert log["sources"] == [case.ctx.book[c]["id"] for c in ("E1", "E2")]
    assert [stage for stage, _ in case.calls] == [READ]
    assert not case.pairs


def test_foreign_passage_refused_even_if_in_allowed_codes(case):
    case.proposal.update(evidence="E3", quote=OTHER)
    with case.local() as client:
        pair = retake.proposal(
            client, case.ctx, case.old, case.ctx.plan["facets"][0], ["E3"]
        )
    assert pair is None


@pytest.mark.parametrize(
    "review",
    [
        {"status": "CONTRADICTED", "issue": "negation"},
        {"status": "INSUFFICIENT"},
        {"evidence": ["E3"]},
        {"evidence": ["E99"]},
        {"issue": "setting"},
        {"claim": "C9"},
    ],
)
def test_editor_must_accept_exact_source_without_further_repair(case, review):
    case.review.update(review)
    log = unchanged(case)
    assert log["review"]["items"][0]["status"] != "supported"
    assert not case.pairs


@pytest.mark.parametrize(
    "scores",
    [
        (0.91, 0.08, 0.01),
        (0.54, 0.45, 0.01),
        (0.02, 0.36, 0.62),
        (0.40, 0.40, 0.20),
        (0.10, 0.45, 0.45),
        RuntimeError("NLI unavailable"),
        (0.8, 0.2),
    ],
)
def test_neutral_tie_strong_contradiction_or_unavailable_keeps_original(case, scores):
    case.scores = scores
    log = unchanged(case)
    assert log["review"]["items"][0]["status"] == "supported"
    assert case.pairs == [("Survey A — " + QUOTE, NEW)]


def test_failure_does_not_retry_another_facet(case):
    case.proposal = RuntimeError("Reader unavailable")
    next_item = bound(case, "The birds did not migrate.", "E5", "D2")
    log = unchanged(case, [case.old, next_item])
    assert log["error"] == "RuntimeError"
    assert [stage for stage, _ in case.calls] == [READ]
    case.local.assert_called_once()


def test_duplicate_answer_is_not_inserted(case):
    duplicate = bound(case, NEW.upper(), "E2", "D2", supported=True)
    unchanged(case, [case.old, duplicate])
    assert [stage for stage, _ in case.calls] == [READ]


def test_one_facet_after_both_reviewers_agree(case):
    sibling = bound(case, "Birds migrated south.", "E5", "D2")
    other = bound(case, OTHER, "E3", "D1", supported=True)
    items = [other, case.old, sibling]
    before = deepcopy(items)
    out, log = retake.retry(items, case.ctx, None, [])
    assert items == before
    assert out[0] == other and out[2] == sibling
    assert log["accepted"] and log["previous"] == before[1]
    new = out[1]
    assert new["repaired_from"] == case.old["id"] and new["id"] != case.old["id"]
    assert new["status"] == "supported" and new["text"] == NEW
    assert new["dependencies"] == ["a"] and new["dimension_ids"] == ["D1"]
    assert new["condition"] == "spring" and new["supporting_quote"] == QUOTE
    assert claims.intact(new, {x["id"]: x for x in case.ctx.cards}, case.ctx.papers)
    assert [stage for stage, _ in case.calls] == [READ, REVIEW]
    body, review = [text for _, text in case.calls]
    assert "Count nests" in body and "Describe migration" not in body
    assert OTHER not in body and sibling["text"] not in body
    assert "More visits followed." in review and OTHER not in review
    assert case.pairs == [("Survey A — " + QUOTE, NEW)]
    case.local.assert_called_once()


def test_initial_editor_must_have_approved_the_binding(case):
    original = [case.old]
    out, log = retake.retry(original, case.ctx, None, [], approved=set())
    assert out is original and log is None
    case.local.assert_not_called()
