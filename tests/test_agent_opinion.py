"""Optional local reread is independent of immutable measured answers."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from research import second_opinion as review


def project():
    return dict(
        status="completed",
        settings={"composer": "2.5"},
        strong={"status": "ready"},
        topic="Which experiment?",
        run_id="r",
        evidence=[dict(id="card", paper_id="p", text="One independent observation was made.")],
        papers=[dict(id="p", title="Report")],
        insights=[
            dict(
                id="a",
                text="One independent observation was made.",
                origin="model",
                editor=False,
                locator=True,
                status="insufficient",
                nli=0.97,
                contradiction=0.001,
                reason="pending",
                version=1,
                evidence_ids=["card"],
                dependencies=["p"],
                passages=["One independent observation was made."],
            )
        ],
    )


@pytest.mark.parametrize(
    "change",
    [
        {"second_opinion": {"valid": False}},
        {"origin": "gap"},
        {"nli": 0.79},
        {"contradiction": 0.2},
        {"dependencies": ["elsewhere"]},
        {"edited": True},
        {"locator": False},
        {"editor": True},
        {"status": "conflict"},
    ],
)
def test_reject_ineligible(change):
    p = project()
    p["insights"][0].update(change)
    with pytest.raises(HTTPException):
        review.eligible(p, "a")


def test_respects_run_limit():
    p = project()
    p["strong"]["rereads"] = 3
    with pytest.raises(HTTPException):
        review.eligible(p, "a")


@pytest.mark.parametrize(
    "vote,nli,accepted",
    [(True, 0.94, True), (True, 0.7, False), (True, 0.96, False), (False, 0.94, False), (None, 0.99, False)],
)
def test_separate_verdict(monkeypatch, vote, nli, accepted):
    p = project()
    row, e = review.eligible(p, "a")

    @contextmanager
    def server():
        yield SimpleNamespace(session=None, url="", load=0)

    def reread(meter, q, items, docs, cards):
        assert len(items) == len(cards) == 1
        meter.stages.append(dict(input=100, output=20))
        return ({} if vote is None else {"a": vote}), {}

    def verify(items, cards, docs, votes, extract):
        assert not extract
        assert not any(k in items[0] for k in ("nli", "editor", "contradiction", "reason"))
        return [
            items[0]
            | dict(status="supported", nli=nli, contradiction=0.01 if nli != 0.96 else None, editor=True)
        ]

    monkeypatch.setattr(review.rt, "release", lambda: None)
    monkeypatch.setattr(review.rt, "server", server)
    monkeypatch.setattr(review.strong_read, "review", reread)
    monkeypatch.setattr(review.referee25, "verify", verify)
    result = review.reread(p, row, e)
    assert result["version"] == 2 and row["version"] == 1 and row["status"] == "insufficient"
    assert (result["status"] == "supported") == accepted
    assert result["second_opinion"]["tokens"] == 120 and result["second_opinion"]["valid"] == (
        vote is not None
    )
    assert result["text"] == row["text"] and result["evidence_ids"] == row["evidence_ids"]
