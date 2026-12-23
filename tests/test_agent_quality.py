"""Regression contracts for the bounded fact path. Inputs below are synthetic unit fixtures."""

import pytest

from research import fact_model, facts, inquiry, quality, slots

A = "We set the default input length to 256 samples before training."
B = "The system estimates parameters using robust local regression."
DOCS = [dict(id="a", title="AlphaNet"), dict(id="b", title="BetaNet")]


def card(pid, text, eid=None):
    return dict(id=eid or pid, paper_id=pid, page=2, kind="text", text=text, version=1)


def opts(**kw):
    return dict(quality=True, generative=True, ranker="bm25", adaptive=False, online=False, model=False) | kw


def test_shared_field_and_numerical_values():
    p = slots.plan("What input length do AlphaNet and BetaNet use?")
    assert p["numeric"]
    assert all(
        any(name in x["query"] and "length" in x["query"] for x in p["slots"]) for name in p["entities"]
    )
    assert slots.measurement("The default is 256.")
    assert not slots.measurement("As of 2022 [33].")
    assert slots.shortfall(slots.plan("How many milliseconds on 14 GPUs?"), [card("a", A)])


def test_abbreviation_and_dedup():
    text = "We use multiple input types, e.g. Audio and video frames."
    assert list(facts.lines(card("a", text))) == [text]
    plan = slots.plan("What input types were used?")
    out = facts.candidates(plan, DOCS, [card("a", text, "1"), card("a", text, "2")])
    assert len(out) == 1 and len(out[0]) == 1


def test_numeric_rescue_does_not_certify_inference(monkeypatch):
    plan = slots.plan("What input length do AlphaNet and BetaNet use?") | dict(refocus=False)
    monkeypatch.setattr(fact_model, "complete", lambda *a: (["0", "0"], [{}, {}]))
    ev = [card("a", A), card("b", B)]
    result = facts.extract(plan, DOCS, ev, {}, "local")
    drafts, _ = facts.draft(plan, result["ledger"], {}, "local")
    assert len(drafts) == 1 and drafts[0]["origin"] == "extract"
    assert drafts[0]["text"] == A
    assert not facts.verify(drafts, [card("b", A, "a")], DOCS)[0]["locator"]


def test_evidence_reuse_depends_on_all_versions(monkeypatch):
    calls = []

    def pick(*args):
        n = len(args[2])
        calls.append(n)
        return ["1"] * n, [{}] * n

    monkeypatch.setattr(fact_model, "complete", pick)
    plan = slots.plan("How did the approaches differ?") | dict(refocus=False)
    ev = [card("a", A), card("b", B)]
    old = facts.extract(plan, DOCS, ev, {}, "local")
    ev[1]["version"] = 2
    new = facts.extract(plan, DOCS, ev, {}, "local", old["picks"])
    assert calls == [2, 1]
    assert [x["paper_id"] for x in new["picks"] if x["reused"]] == ["a"]


@pytest.mark.parametrize(
    "tokens,retries,expected", [(0, 0, "retrieval"), (6801, 0, "visualization"), (1, 1, "visualization")]
)
def test_gap_routing_is_bounded(tokens, retries, expected):
    s = quality.initial(dict(topic="What input length?", papers=[{}] * 48), opts(adaptive=True))
    s["slot_plan"] = slots.plan(s["topic"])
    s["budget"].update(tokens=tokens, calls=5, retries=retries)
    s["coverage"] = dict(missing=["input length"], open=[])
    assert quality.route(s, project=False)["route"] == expected
    assert quality.route(s, project=True)["route"] == "visualization"


def test_no_source_cannot_generate(monkeypatch):
    monkeypatch.setattr(fact_model, "complete", lambda *a: pytest.fail("generation without evidence"))
    s = quality.initial(dict(topic="Can the method generalize?", papers=[]), opts(adaptive=True))
    state = quality.workflow().invoke(s)
    assert not state["chosen_pointers"] and state["budget"]["tokens"] == 0
    assert state["budget"]["retries"] == 1
    assert state["insights"][0]["status"] == "insufficient"


def test_local_model_failure_keeps_quotation(monkeypatch):
    def missing(*a):
        raise FileNotFoundError()

    monkeypatch.setattr(fact_model, "complete", missing)
    ev = [card("a", A)]
    p = slots.plan("What input length?") | dict(refocus=False)
    phase = facts.extract(p, DOCS, ev, {}, "local")
    rows, _ = facts.draft(p, phase["ledger"], {}, "local")
    checked = inquiry.validate(p, rows, ev, DOCS)
    assert phase["warnings"] and checked[0]["origin"] == "extract" and checked[0]["text"] == A


def test_missing_is_not_a_citation():
    row = facts.gap("topic", "Unknown shared setting")
    assert row["status"] == "insufficient" and not row["evidence_ids"] and not row["locator"]


def test_bad_model_is_not_a_network_fallback(monkeypatch):
    monkeypatch.setenv("PAPERLENS_FACT_MODEL", "not-a-local-model")
    with pytest.raises(ValueError):
        fact_model.active()


def test_parameter_assignment_prefers_explicit_condition():
    from research import field_scan
    text = "The solver defaults to a batch size of 16 for training."
    ev = card("a", text)
    other = card("a", "The optimizer used a larger batch size of 64 during evaluation.", "extra")
    p = DOCS[0] | dict(blocks=[other, ev])
    spec = slots.plan("What is the default batch size of the solver?")
    match = field_scan.best(spec, p)
    assert match["premise"] == text and match["explicit"]
    phase = dict(missing=[], ledger=[dict(order=0, premise=B, paper_id="a")])
    revised = field_scan.supplement(spec, phase, {"a": match}, [p])
    assert revised["ledger"][0]["premise"] == text and revised["ledger"][0]["fallback"]
    assert phase["ledger"][0]["premise"] == B


def test_table_feedback_has_no_sentence_coverage():
    state = quality.initial(dict(topic="Is speed the same?", papers=[]), opts(adaptive=True))
    state.update(quality.planner(state), table_mode=True, shortlist=[])
    state["budget"]["retries"] = 1
    assert quality.evidence(state, None, None)["shortlist"] == []
