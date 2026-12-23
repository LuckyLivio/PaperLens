"""Exercise incremental evaluation bookkeeping with no model or service calls."""

from copy import deepcopy

import pytest

from eval22 import increment as inc


@pytest.fixture
def sample():
    q = inc.questions()[0]
    papers, cards = [], []
    for ref in q["refs"]:
        pid = ref["paper_id"]
        if {"id": pid} not in papers:
            papers.append({"id": pid})
            cards.append(
                {
                    "id": "e-" + pid,
                    "paper_id": pid,
                    "text": ref["quote"],
                    "version": 1,
                    "page": ref["page"],
                }
            )
    return q, papers, cards


def output(cards):
    # Deliberately select the second input first to detect accidental use of
    # corpus order or raw rank instead of the ledger.
    ledger, items, picks = [], [], []
    for card in reversed(cards):
        pid = card["paper_id"]
        picks.append({"paper_id": pid, "reused": False})
        ledger.append(
            {
                "id": pid,
                "paper_id": pid,
                "evidence_id": card["id"],
                "premise": card["text"],
            }
        )
        items.append(
            {
                "id": pid,
                "text": card["text"],
                "origin": "extract",
                "status": "supported",
                "changed": True,
                "evidence_ids": [card["id"]],
                "dependencies": [pid],
                "passages": [card["text"]],
            }
        )
    return {
        "phase": {"ledger": ledger},
        "chosen_pointers": picks,
        "evidence": cards,
        "insights": items,
        "seconds": 2.0,
        "budget": {"tokens": 20},
        "warnings": [],
    }


def test_order_branch_and_no_scoring_leakage(sample):
    question, papers, pool = sample
    seen = []

    def invoke(topic, arm, docs, cards, previous):
        assert arm == "fixed" and topic == question["topic"]
        if previous:
            assert "audit" not in previous and "metrics" not in previous
        seen.append((docs, cards, previous and previous["sequence"]))
        row = output(cards)
        row["sequence"] = len(seen)
        if previous:
            previous["insights"].clear()
            row["chosen_pointers"][-1]["reused"] = True
            row["insights"][-1]["changed"] = False
            row["budget"]["tokens"] = 12
            row["seconds"] = 1.5
        return row

    result = inc.trial(question, papers, pool, invoke)
    assert seen == [
        (papers, pool, None),
        (papers[:1], pool[:1], 1),
        (papers, pool, 2),
        (papers, pool, None),
    ]
    assert result["selection"] == "ledger" and result["removed"] == papers[1]["id"]
    assert "metrics" not in result["runs"]["remove"]["audit"]
    audit = result["runs"]["restore"]["audit"]
    assert audit["reused"] == audit["rewritten"] == 1
    assert audit["picked"] == audit["reused_picks"] == 1
    assert audit["not_grounded"] == audit["not_retrieved"] == audit["invalid"] == []
    assert audit["metrics"]["complete"] == 1
    for name in ("restore_vs_warm", "restore_vs_initial"):
        diff = result["pairs"][name]
        assert diff["same_ledger"] and diff["same_evidence"] and diff["same_claims"]
        assert diff["saved_tokens"] == 8 and diff["saved_seconds"] == 0.5
    assert result["pairs"]["warm_vs_initial"]["saved_tokens"] == 0
    assert "dev-01" in inc.report([result])


def test_empty_selection_fallback_and_gap_does_not_count_as_rewrite(sample):
    q, papers, pool = sample
    row = output([])
    row["insights"] = [
        {
            "id": "gap",
            "origin": "gap",
            "status": "insufficient",
            "changed": True,
            "text": "missing",
            "evidence_ids": [],
            "dependencies": [],
            "passages": [],
        }
    ]
    assert inc.choose(row, papers) == (papers[0]["id"], "input")
    row["evidence"] = pool[::-1]
    assert inc.choose(row, papers) == (papers[1]["id"], "evidence")
    metrics = inc.measure(row, q, pool)
    assert metrics["gaps"] == 1 and not metrics["rewritten"] and not metrics["reused"]
    assert metrics["not_retrieved"] == [] and metrics["not_grounded"] == [0, 1, 2]


def test_reference_change_and_model_drift_are_separated(sample):
    q, _, pool = sample
    full = output(pool)
    full["audit"] = inc.measure(full, q, pool)
    changed = deepcopy(full)
    changed["evidence"].reverse()
    changed["insights"][0]["passages"] = ["passage has been replaced"]
    diff = inc.compare(changed, full)
    assert not diff["same_evidence"] and not diff["lost_evidence"]
    assert not diff["same_claims"] and diff["same_text_status"]
    assert inc.dangling(changed, pool) == [["insight", pool[1]["paper_id"]]]
    changed["insights"][0].update(status="insufficient", text="missing")
    changed["audit"] = inc.measure(changed, q, pool)
    diff = inc.compare(changed, full)
    assert not diff["same_text_status"] and diff["lost_targets"] == [2]
    assert diff["changed_fields"][pool[1]["paper_id"]] == ["text", "status", "passages"]
    assert inc.compare(full, changed)["gained_targets"] == [2]


def test_stale_reused_evidence_is_visible_even_if_status_is_supported(sample):
    _, _, pool = sample
    result = output(pool)
    old = result["insights"][0]
    old["changed"] = False
    bad = inc.dangling(result, pool[:1])
    assert ["insight", old["id"]] in bad
    assert ["evidence", pool[1]["id"]] in bad
    assert ["pick", pool[1]["paper_id"]] in bad
    result["evidence"] = pool[:1]
    assert ["ledger", pool[1]["paper_id"]] in inc.dangling(result, pool[:1])


def test_failure_does_not_reset_restored_branch_or_remove_hot_control(sample):
    def invoke(topic, arm, docs, cards, previous):
        if previous is not None:
            raise RuntimeError("selection failed")
        return output(cards)

    row = inc.trial(*sample, invoke)
    assert list(row["runs"]) == ["initial", "warm"]
    assert row["errors"]["remove"]["reason"] == "RuntimeError"
    assert row["errors"]["restore"]["skipped_after"] == "remove"
    assert list(row["pairs"]) == ["warm_vs_initial"]
    assert "remove, restore" in inc.report([row])


def test_no_other_split_and_no_subset(sample):
    assert len(inc.questions()) == 12
    q, papers, pool = sample
    with pytest.raises(ValueError, match="Development questions only"):
        inc.trial(q | {"id": "outside-dev"}, papers, pool, None)
