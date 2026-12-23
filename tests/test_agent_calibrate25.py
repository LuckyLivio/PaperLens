"""Fixture-level protocol tests. No local model, network, or generated score is needed."""

import json
from contextlib import contextmanager

import pytest

from eval25 import calibrate as cal
from research import semantics


def test_only_proposed_claims_and_original_blocks(monkeypatch):
    real = cal.strong_answer.parse

    def copied(*args, **kwargs):
        parsed, gaps, bad = real(*args, **kwargs)
        for x in parsed:
            x["origin"] = "extract"
        return parsed, gaps, bad

    monkeypatch.setattr(cal.strong_answer, "parse", copied)
    audit, labels, docs, cards, items = cal.prepare()
    assert len(docs) == 7 and len(cards) == 15 and len(items) == len(labels) == 30
    for i, (label, x) in enumerate(zip(labels, items, strict=True)):
        card = cards[i // 2]
        assert x["origin"] == "model" and x["text"] == label["claim"]
        assert x["evidence_ids"] == [card["id"]] and x["passages"] == [card["text"]]
        assert x["dependencies"] == [label["paper_id"]]
        assert card["page"] == audit["locations"][i // 2]["page"]
        assert "expected" not in x and "block" not in card


def test_plain_protocol_no_editor_same_batch_and_exclusive_output(monkeypatch, tmp_path):
    calls = []

    def predict(pairs):
        calls.append(pairs)
        return [[0.05, 0.56, 0.39] for _ in pairs]

    monkeypatch.setattr(cal, "OUT", tmp_path)
    monkeypatch.setattr(cal.rt, "server", lambda: pytest.fail("No editor allowed"))
    monkeypatch.setattr(semantics, "predict", predict)
    path = cal.run("pilot")
    report = json.loads(path.read_text(encoding="utf8"))
    assert path.name == "pilot-pairs.json"
    assert not report["review"] and report["editor_model"] is None
    assert calls[0] and calls[0] == calls[1]
    assert len(report["results"]) == 30
    for row in report["results"]:
        assert row["editor"] is None
        assert row["v24"]["locator"] and row["v25"]["locator"]
        assert row["v24"]["nli"] == row["v25"]["first_verdict"]["nli"]
    n = len(calls)
    with pytest.raises(FileExistsError):
        cal.run("pilot")
    with pytest.raises(ValueError):
        cal.run("../invalid")
    assert len(calls) == n


def test_shared_editor_closes_before_nli_and_omitted_vote_stays_unknown(monkeypatch):
    order = []

    @contextmanager
    def server():
        order.append("start")
        yield cal.rt.Client(None, "unused")
        order.append("stop")

    def complete(self, prompt):
        assert cal.QUESTION in prompt[-1]["content"]
        assert prompt[-1]["content"].count("Proposed:") == 2
        assert "expected" not in prompt[-1]["content"]
        order.append("pair")
        return "[C1] NO", {}

    def predict(pairs):
        assert "stop" in order
        return [[0.03, 0.95, 0.02] for _ in pairs]

    monkeypatch.setattr(cal.rt, "server", server)
    monkeypatch.setattr(cal.rt, "release", lambda: order.append("release"))
    monkeypatch.setattr(cal.compose25.Meter, "complete", complete)
    monkeypatch.setattr(cal.compose25.Meter, "count", lambda self, prompt: 100)
    monkeypatch.setattr(semantics, "predict", predict)
    report = cal.evaluate(editor=True)
    assert order == ["release", "start"] + ["pair"] * 15 + ["stop", "release"]
    assert len(report["review"]) == 15
    for log, a, b in zip(report["review"], report["results"][::2], report["results"][1::2], strict=True):
        assert log["missing"] == [b["claim_id"]] and log["seconds"] >= 0
        assert a["editor"] is False and b["editor"] is None
        assert a["v24"]["status"] != "supported" and a["v25"]["status"] != "supported"


def test_ternary_disagreement_is_distinct_from_binary_rejection():
    cases = [
        ("supported", "conflict"),
        ("insufficient", "supported"),
        ("conflict", "insufficient"),
        ("supported", "supported"),
    ]
    rows = [
        dict(line=i + 1, pair=i // 2 + 1, expected=e, arm=dict(status=s, reason=""))
        for i, (e, s) in enumerate(cases)
    ]
    counts = cal.summarize(rows, "arm")
    assert counts["false_reject"] == [1] and counts["false_accept"] == [2]
    assert counts["exact"] == 1 and counts["binary_correct"] == 2 and counts["both_binary_correct"] == 1
