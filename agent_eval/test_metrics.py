"""Unit fixtures exercise scoring only. They never enter an evaluation run."""
from copy import deepcopy
from .data import cases, inputs
from .metrics import contains, incremental, score, summarize, paired


def test_evidence_spans_and_partition():
    ids = set()
    for split, n in (("dev", 10), ("test", 50)):
        rows = list(cases(split))
        assert len(rows) == n+n//5
        for c in rows[:n]:
            _, docs = inputs(c)
            assert len(c["refs"]) == len(docs) == 2
            for r, p in zip(c["refs"], docs):
                assert p["id"] == r["paper_id"] and p["id"] not in ids
                ids.add(p["id"])
                assert p["abstract"][r["start"]:r["end"]].replace(" %", "%") == r["value"]
                assert set(p) == {"id", "title", "abstract"}
        for c in rows[n:]:
            assert not c["refs"] and len(c["papers"]) == 2


def test_units():
    assert contains("86.02 % accuracy.", "86.02%")
    assert contains("score = 0.41.", "0.41")
    assert not contains("score = 0.415", "0.41")
    assert not contains("score = 0.415%", "0.415")
    assert not contains("score = 140.5%", "40.5%")
    assert not contains("score = 20.5", "20.5%")


def quoted(c):
    cards = [dict(id=p["id"], paper_id=p["id"], text=p["abstract"]) for p in c["papers"]]
    claims = [dict(status="unchecked", id=e["id"], paper_id=e["paper_id"],
                   text=e["text"], evidence_ids=[e["id"]]) for e in cards]
    return dict(id=c["id"], seconds=1, result=dict(claims=claims, evidence=cards,
                changed=["a", "b"], budget=dict(tokens=0, retries=0, calls=1)))


def test_swapped_citations_and_number_tamper():
    c = next(cases("dev"))
    row = quoted(c)
    assert score(c, row)["complete"]
    left, right = row["result"]["claims"]
    left["evidence_ids"] = right["evidence_ids"]
    right["text"] = right["text"].replace(c["refs"][1]["value"], "100%")
    assert score(c, row)["copied"] == 0
    assert not score(c, row)["complete"]
    right["evidence_ids"] = ["missing"]
    assert score(c, row)["cited"] == 0


def test_refusal_requires_success():
    c = list(cases("dev"))[-1]
    assert not score(c, {"error": "request failed"})["correct_refusal"]
    assert not score(c, quoted(c))["correct_refusal"]
    row = quoted(c)
    for claim in row["result"]["claims"]:
        claim["status"] = "insufficient"
    assert score(c, row)["correct_refusal"]
    assert summarize([row], {c["id"]: c})["quote_support"] is None


def test_incremental_and_sign_test():
    qs = {c["id"]: c for c in list(cases("dev"))[:6]}
    left = {k: quoted(c) for k, c in qs.items()}
    right = deepcopy(left)
    for r in right.values():
        r["result"]["claims"].reverse()
    assert incremental(qs, left, right)["identical"] == 6
    for r in right.values():
        r["result"]["claims"].pop()
    assert incremental(qs, left, right)["lost"] == 6
    assert paired(qs, left, right)["p"] == 0.03125
