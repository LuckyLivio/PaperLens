from copy import deepcopy
from types import SimpleNamespace

from research.accuracy import claims, completeness as c, report, verify
from research.accuracy.context import Context

PAPERS = [{"id": "paper", "title": "Test", "version": 1}]
Q = "List Alpha and Beta latency and error under Fold3. Is lower latency accompanied by lower error?"


def fact(e, m, n, unit="", fold="Fold3", table="t"):
    row = f"{fold} / {e}"
    col = f"Sampler / {m}"
    bbox = [0, 0, 0.5, 0.5]
    card = dict(
        id=f"{e}-{m}",
        paper_id="paper",
        text=f"{row} | {col} | {n}",
        bbox=bbox,
        page=2,
        kind="table",
        table_id=table,
        table_number="2",
        observations=[dict(bbox=bbox, row=row, column=col, number_text=n, unit=unit)],
    )
    claim = claims.bind(
        Q, PAPERS, card["text"], [card], status="SUPPORTED", origin="extract"
    )
    return claim | {"coordinate": {"eid": card["id"]}, "metric": m}, card


def task(kind, metrics, conditions=()):
    return dict(
        id="T1",
        span=Q,
        kind=kind,
        entities=["Alpha", "Beta"],
        metrics=metrics,
        conditions=list(conditions),
    )


def assess(t, pairs, **kw):
    items, evidence = zip(*pairs)
    return c.assess(Q, [t], list(items), list(evidence), PAPERS, **kw)


def status(r):
    return r["tasks"][0]["status"]


def test_real_coordinate_retains_all_citations_and_opposite_order():
    pairs = [
        fact("Alpha", "latency", "2", "s"),
        fact("Beta", "latency", "4000", "ms"),
        fact("Alpha", "error", "7"),
        fact("Beta", "error", "3"),
    ]
    t = task("comparison", ["latency", "error"], ["Fold3"])
    lookup = {card["id"]: card for _, card in pairs}
    observations = [c.observation(item, lookup) for item, _ in pairs]
    direct_status, conclusion = c.compare(Q, t, observations, PAPERS)
    assert direct_status == "answered"
    assert set(conclusion["evidence_ids"]) == set(lookup)
    r = assess(t, pairs)
    assert r["conclusions"] == [conclusion]
    assert r["complete"] and status(r) == "answered"
    assert "opposite directions" in r["conclusions"][0]["text"]
    assert len(r["conclusions"][0]["evidence_ids"]) == 4
    assert "[P1 · p.2]" in report.render(
        r["conclusions"], PAPERS, {e["id"]: e for _, e in pairs}
    )
    assert status(assess(task("fact", ["latency", "error"]), pairs[:-1])) == "missing"


def test_tie_vs_conflict_vs_unknown_and_stale_version():
    t = task("comparison", ["latency"])
    a = fact("Alpha", "latency", "2", "s")
    assert status(assess(t, [a, fact("Beta", "latency", "2000", "ms")])) == "tied"
    assert (
        status(assess(t, [a, fact("Beta", "latency", "2000", "GB")])) == "incomparable"
    )
    assert (
        status(assess(t, [a, fact("Beta", "latency", "2", "s", fold="Fold5")]))
        == "incomparable"
    )
    assert (
        status(assess(t, [a, fact("Beta", "latency", "2", "s", table="other")]))
        == "missing"
    )
    for unknown_unit in ("", "ticks"):
        r = assess(t, [a, fact("Beta", "latency", "2", unknown_unit)])
        assert status(r) == "missing" and r["conclusions"] == []
    b, card = fact("Beta", "latency", "2", "s")
    assert status(assess(t, [a, (b, card | {"version": 2})])) == "missing"


def test_intent_must_match_operation_ordered_roles_and_published_claim():
    a, ea = fact("Alpha", "latency", "2", "s")
    b, eb = fact("Beta", "latency", "3", "s")
    request = {
        "id": "I1",
        "operation": "part_percentage",
        "span": Q,
        "metric": "latency",
        "roles": [{"role": "part"}, {"role": "reference"}],
    }
    intent = {"version": "number-intent-v1", "requests": [request]}
    binding = {
        "intent_id": "I1",
        "contract_operation": "part_percentage",
        "metric": "latency",
        "version": "structured-coordinates-v5",
        "codes": ["V1", "V2"],
        "operand_roles": [
            {"code": "V1", "role": "part"},
            {"code": "V2", "role": "reference"},
        ],
    }
    calc = claims.bind(
        Q,
        PAPERS,
        "Alpha is 66.67% of Beta.",
        [ea, eb],
        status="SUPPORTED",
        origin="calculation",
        numbers={
            "binding": binding,
            "inputs": [{"source": ea["id"]}, {"source": eb["id"]}],
        },
    )
    available = [ea, eb]
    t = task("calculation", ["latency"])
    assert (
        status(c.assess(Q, [t], [calc], available, PAPERS, intent=intent)) == "answered"
    )
    for bad in ([], [a, b], [claims.verdict(calc, "INSUFFICIENT", "Rejected")]):
        assert (
            status(c.assess(Q, [t], bad, available, PAPERS, intent=intent)) == "missing"
        )
    for field, value in [
        ("intent_id", "I2"),
        ("contract_operation", "factor"),
        ("operand_roles", list(reversed(binding["operand_roles"]))),
    ]:
        bad = deepcopy(calc)
        bad["calculation"]["binding"][field] = value
        assert (
            status(c.assess(Q, [t], [bad], available, PAPERS, intent=intent))
            == "missing"
        )


def test_entity_type_requires_own_evidence_and_handles_neutral_names():
    card = {
        "id": "e",
        "text": "Alpha is an algorithm. Beta is a dataset. Gamma appears at 6.00.",
    }
    base = {
        "id": "model",
        "origin": "model",
        "status": "supported",
        "evidence_ids": ["e"],
    }
    assert verify.entity_roles(
        base | {"text": "The dataset Alpha shows 6.00."}, [card]
    ) == [{"entity": "alpha", "role": "dataset"}]
    assert not verify.entity_roles(
        base | {"text": "The Alpha method uses the Beta dataset."}, [card]
    )
    assert not verify.entity_roles(
        base | {"text": "For Gamma, the value is 6.00."}, [card]
    )
    assert verify.entity_roles(base | {"text": "Gamma is a dataset."}, [card])
    assert verify.entity_roles(
        base | {"text": "Alpha dataset"}, [{"text": "Alpha is not a dataset."}]
    )
    kept, trail = verify.guard_entity_roles([base | {"text": "Alpha dataset"}], [card])
    assert kept[0]["status"] == "insufficient" and trail[0]["evidence_ids"] == ["e"]


def test_semantic_review_rejects_quote_from_unbound_card(monkeypatch):
    ea = {"id": "e1", "paper_id": "paper", "text": "Alpha has a latency of 2 seconds."}
    eb = {"id": "e2", "paper_id": "paper", "text": "Beta has a latency of 3 seconds."}
    ctx = Context(PAPERS, [ea, eb], {})
    claim = claims.bind(Q, PAPERS, ea["text"], [ea], status="SUPPORTED")
    monkeypatch.setattr(
        verify.req,
        "complete",
        lambda *a, **k: {"claim": "C1", "evidence": "E2", "quote": eb["text"]},
    )
    assert verify.check_obligation(
        SimpleNamespace(), ctx, task("fact", ["latency"]), [claim]
    ) == ([], None)
    monkeypatch.setattr(
        verify.req,
        "complete",
        lambda *a, **k: {"claim": "C1", "evidence": "E1", "quote": ea["text"]},
    )
    supporting, witness = verify.check_obligation(
        SimpleNamespace(), ctx, task("fact", ["latency"]), [claim]
    )
    assert supporting == [claim] and witness["quote"] == ea["text"]


def test_manual_edit_recomputes_and_removes_now_unsupported_comparison(monkeypatch):
    pairs = [fact("Alpha", "latency", "2", "s"), fact("Beta", "latency", "3", "s")]
    items, cards = map(list, zip(*pairs))
    t = task("comparison", ["latency"])
    ledger = c.assess(Q, [t], items, cards, PAPERS)
    conclusion = ledger["conclusions"][0]
    project = {
        "topic": Q,
        "slot_plan": report.attach(Q, {"facets": []}, {}),
        "papers": PAPERS,
        "evidence": cards,
        "insights": [items[0], items[1] | {"edited": True}, conclusion],
        "accuracy26": {"obligations": {"proposal": {"tasks": [t]}}},
        "strong": {},
        "charts": [],
    }
    monkeypatch.setattr(
        report, "selected", lambda _: SimpleNamespace(revision="accuracy-31e")
    )
    report.update(project)
    assert status(project["accuracy26"]["obligations"]) == "missing"
    assert not project["coverage"]["answer_complete"]
    assert conclusion["text"] not in project["synthesis"]
    assert "Insufficient evidence" in project["synthesis"]


def test_literal_grounding_and_missing_synthesis():
    tasks, issues = c.grounded(
        Q, {"tasks": [task("fact", ["latency"]), task("fact", ["accuracy"])]}
    )
    assert len(tasks) == 1 and issues
    assert report.answer_gaps(
        Q, {"tasks": [{"span": Q, "status": "missing"}], "issues": issues}
    )[0].endswith(Q)
