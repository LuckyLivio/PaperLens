"""2.4 reporting only. No local model, retriever, or unseen benchmark required."""

import csv
import json

import pytest

from eval24 import report as rep
from general_eval import metrics


@pytest.fixture
def example(monkeypatch):
    """In-memory accounting fixtures, never saved as study results."""
    card = {
        "id": "a",
        "page": 1,
        "paper_id": "article",
        "text": "The first setting has an absolute score of 92%.",
    }
    ref = {"page": 1, "paper_id": "article", "quote": card["text"], "answer": "92%", "aliases": []}
    q = {"id": "dev-a", "cluster": "a", "domain": "A", "topic": "Query A", "refs": [ref], "kind": "survey"}
    neg = {
        "id": "dev-b",
        "cluster": "b",
        "domain": "B",
        "topic": "Query B",
        "refs": [],
        "kind": "unanswerable",
    }
    monkeypatch.setattr(metrics, "source", lambda _: {("article", 1): [metrics.norm(card["text"])]})
    claim = {"status": "supported", "origin": "model", "text": card["text"], "evidence_ids": ["a"]}
    quote = claim | {"origin": "extract"}
    gap = {"status": "insufficient", "origin": "gap", "text": "Unknown.", "evidence_ids": []}

    def record(question, statements, arm):
        s = metrics.score(question, [card], statements)
        model = metrics.score(question, [card], [x for x in statements if x["origin"] == "model"])
        return {
            "id": question["id"],
            "topic": question["topic"],
            "arm": arm,
            "metrics": s,
            "model_score": model,
            "insights": statements,
            "evidence": [card],
            "seconds": 1,
            "budget": {"tokens": 100, "completion_tokens": 10},
        }

    return [q, neg], [record(q, [claim, quote], "matrix"), record(neg, [gap], "matrix")]


def test_paired_cluster_draws_exclude_ties_from_sign_test():
    a = {i: {"cluster": 1 if i < 4 else 2, "complete": int(i < 4), "context_hash": "full"} for i in range(6)}
    b = {i: r | {"complete": 0, "context_hash": "short" if i == 0 else "full"} for i, r in a.items()}
    p = rep.paired(a, b, "complete")
    assert p["paired"] == 6 and p["clusters"] == 2
    assert (p["wins"], p["losses"], p["ties"]) == (4, 0, 2)
    assert p["mean_delta"] == pytest.approx(4 / 6)
    assert (p["ci_low"], p["ci_high"]) == (0, 1)
    assert p["p_two_sided"] == 0.125 and p["same_ordered_context"] == 5
    assert rep.paired(b, b, "complete")["p_two_sided"] is None
    assert rep.paired({0: a[0]}, b, "complete")["ci_low"] is None


def test_quoted_and_generated_hits_can_overlap(example):
    qs, rows = example
    data, samples, facts, groups = rep.calculate(rows, qs, metrics.score, "matrix", "dev")
    assert data["arms"]["matrix"]["passed"] == 2
    assert samples[0]["grounded"] == samples[0]["model_grounded"] == samples[0]["extract_grounded"] == 1
    assert len(facts) == 1 and facts[0]["outcome"] == "both"
    assert data["arms"]["matrix"]["pooled"]["target_precision"]["denominator"] == 2
    assert data["arms"]["matrix"]["valid_n"]["answerable_complete"] == 1
    assert data["arms"]["matrix"]["valid_n"]["correct_refusal"] == 1
    assert any(g["split_by"] == "source" and g["group"] == "pdf" and g["passed"] == 1 for g in groups)


def test_before_loss_and_oracle_has_separate_denominator(example):
    qs, rows = example
    task = rows[0]
    empty = metrics.score(qs[0], task["evidence"], [])
    changed = task | {
        "arm": "oss-oracle",
        "before": task["metrics"],
        "metrics": empty,
        "model_score": empty,
        "insights": [],
        "rejected": ["unresolved"],
        "usage": {"seconds": 0.25, "output": 10},
    }
    data, samples, facts, groups = rep.calculate([*rows, changed], qs, metrics.score, "oss-oracle", "dev")
    assert data["missing"] == {"oss-oracle": ["dev-b"]}
    assert data["paired"][0]["paired"] == 1
    stats = data["arms"]["oss-oracle"]["verification"]
    diffs = list(rep.changes(samples, "oss-oracle"))
    assert len(diffs) == 1 and diffs[0]["outcome"] == "loss"
    assert data["arms"]["oss-oracle"]["macro"]["combined_tps"] == 40
    assert stats["lost"] == stats["losses"] == stats["rejected"] == 1 and stats["gained"] == 0
    assert facts[-1]["outcome"] == "lost_after_check"
    assert any(
        g["arm"] == "oss-oracle" and g["group"] == "unanswerable" and g["missing"] == 1 for g in groups
    )
    with pytest.raises(ValueError, match="Oracle"):
        rep.calculate([*rows, changed], qs, metrics.score, "matrix", "heldout")


def test_rejected_false_premise_is_not_an_accepted_hit(example):
    qs, rows = example
    q = qs[0] | {"kind": "conflict"}
    ev = rows[0]["evidence"]
    rejected = rows[0]["insights"][0] | {"status": "conflict"}
    row = rows[0] | {
        "insights": [rejected],
        "metrics": metrics.score(q, ev, [rejected]),
        "model_score": metrics.score(q, ev, []),
    }
    data, _, facts, _ = rep.calculate([row, rows[1]], [q, qs[1]], metrics.score, "matrix", "dev")
    arm = data["arms"]["matrix"]
    assert arm["passed"] == 2 and arm["macro"]["conflict_detected"] == 1
    assert arm["accepted"]["complete"] == arm["accepted"]["refusals"] == 1
    assert arm["accepted"]["conflict_detected"] == arm["accepted"]["grounded"] == 0
    assert facts[0]["final"] == 1 and facts[0]["accepted"] == 0


def test_fail_closed_on_malformed_inputs(example):
    qs, rows = example
    cases = [
        ([rows[0]], "Missing runs"),
        ([*rows, rows[0]], "duplicate"),
        ([rows[0], rows[1] | {"seal": "another"}], "Mixed"),
        ([rows[1] | {"arm": "oss-oracle"}], "Missing primary"),
        ([*rows, rows[1] | {"arm": "oss-oracle"}], "Missing runs"),
        ([rows[1], {k: v for k, v in rows[0].items() if k != "metrics"}], "screened"),
    ]
    for broken, reason in cases:
        with pytest.raises(ValueError, match=reason):
            rep.calculate(broken, qs, metrics.score, "matrix", "dev")


@pytest.mark.skipif(
    not (rep.OUT / "dev-matrix.jsonl.gz").exists(), reason="Local 2.4 development replay unavailable"
)
def test_existing_dev_log_writes_readable_report(tmp_path):
    path = rep.OUT / "dev-matrix.jsonl.gz"
    rows = rep.read_jsonl(path)
    data = rep.report(path, "dev", "matrix", tmp_path)
    totals = data["arms"]["matrix"]
    assert totals["n"] == len(rows)
    assert totals["passed"] == sum(r["metrics"]["complete"] for r in rows)
    assert totals["cost_totals"]["tokens"] == sum(r["budget"]["tokens"] for r in rows)
    assert json.loads((tmp_path / "summary.json").read_bytes()) == data
    with (tmp_path / "targets.csv").open(encoding="utf-8-sig") as f:
        assert len(list(csv.DictReader(f))) == sum(r["metrics"]["counts"]["refs"] for r in rows)
    assert (tmp_path / "overview.png").read_bytes().startswith(b"\x89PNG")
    assert "开发集" in (tmp_path / "report.md").read_text("utf8")
