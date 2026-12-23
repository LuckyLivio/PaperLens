"""CPU-only source checks. No stored system responses or ranking models are read."""
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from general_eval.metrics import has, norm, score

BASE = Path(__file__).parent


def rows(name):
    return list(map(json.loads, (BASE / f"{name}.jsonl").read_text(encoding="utf8").splitlines()))


def test_disjoint_pools():
    for key in ("title", "id", "sha256", "url"):
        assert not ({p[key] for p in rows("dev_papers")} & {p[key] for p in rows("test_papers")})
    for key in ("cluster", "topic"):
        assert not ({q[key] for q in rows("dev")} & {q[key] for q in rows("test")})


@pytest.mark.parametrize("split,n_papers,n_questions,n_neg", [("dev",9,12,2), ("test",45,60,10)])
def test_reference_provenance(split,n_papers,n_questions,n_neg):
    papers = {p["id"]:p for p in rows(split+"_papers")}
    questions = rows(split)
    assert len(questions) == len({q["topic"] for q in questions}) == n_questions
    assert len(papers) == n_papers
    assert Counter(q["kind"] for q in questions)["unanswerable"] == n_neg
    assert {r["paper_id"] for q in questions for r in q["refs"]} == set(papers)
    for p in papers.values():
        assert p["title"] and all(p["authors"]) and p["authors"] and p["year"]
        assert re.fullmatch(r"[a-f0-9]{64}", p["sha256"])
        assert p["url"].startswith("https://") and p["pdf_url"].startswith("https://")
        assert p["license"] == "https://creativecommons.org/licenses/by/4.0/"
        for block in p["blocks"]:
            assert block["text"]
            if block["kind"] == "abstract":
                assert block["page"] == 0 and block["text"] in p["abstract"]
            else:
                assert block["kind"] == "text" and 1 <= block["page"] <= p["pages"]
    for q in questions:
        assert q["rubric"][0]
        if q["kind"] == "unanswerable":
            assert not q["refs"]
            continue
        assert len({r["paper_id"] for r in q["refs"]}) >= 2
        for ref in q["refs"]:
            p = papers[ref["paper_id"]]
            assert has(norm(ref["quote"]), ref["answer"])
            assert dict(text=ref["quote"], page=ref["page"], kind=ref["kind"]) in p["blocks"]


def test_scores_validate_the_page_and_content():
    question = rows("dev")[0]
    ref = question["refs"][0]
    card = dict(id="one", paper_id=ref["paper_id"], text=ref["quote"], page=ref["page"])
    claim = dict(text=card["text"], evidence_ids=["one"], status="supported")
    ok = score(question,[card],[claim])
    assert ok["mrr"] == 1 and ok["citation_support"] == 1 and not ok["complete"]
    for invalid in (dict(card,page=-1),dict(card,text="Unverifiable data "+card["text"])):
        got = score(question,[invalid],[claim])
        assert got["mrr"] == got["cited_recall"] == got["citation_support"] == 0


def test_no_free_credit_for_empty_answer_or_bare_contradiction():
    question = next(q for q in rows("dev") if q["kind"]=="unanswerable")
    refusal = dict(text="No available evidence.",status="insufficient",evidence_ids=[])
    assert score(question, [], [])["complete"] == 0
    assert score(question, [], [refusal])["complete"] == 1
    assert score(question, [], [refusal,dict(refusal,status="supported")])["complete"] == 0
    conflict = next(q for q in rows("dev") if q["kind"]=="conflict")
    assert score(conflict, [], [dict(refusal,status="conflict")])["conflict_detected"] == 0
    ref = conflict["refs"][0]
    card = dict(id="one",paper_id=ref["paper_id"],text=ref["quote"],page=ref["page"])
    for status in ("insufficient","conflict"):
        claim = dict(text=card["text"],status=status,evidence_ids=["one"])
        result = score(conflict,[card],[claim])
        assert result["conflict_detected"] == 1 and result["complete"] == 0
