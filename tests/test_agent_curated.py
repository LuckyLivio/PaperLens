from research import matrix_select as ms
from research import matrix_write, slots
from research import project_matrix as pm


def case():
    plan = slots.plan("Compare these image sampling methods.") | dict(refocus=False)
    docs = [dict(id=x, title=f"Sampling {x}", source="local", has_pdf=True) for x in "abc"]
    ev = [
        dict(
            id="e" + x,
            paper_id=x,
            version=1,
            page=1,
            text=f"We propose adaptive image sampling via kernel {x}.",
            kind="text",
        )
        for x in "abc"
    ]
    rows, errors = ms.candidates(plan, docs, ev, {})
    assert not errors
    return dict(
        papers=docs,
        evidence=ev,
        candidates=rows,
        slot_plan=plan,
        settings={},
        insights=[],
        affected=[],
        topic=plan["question"],
        local_name="local",
    )


def test_project_coverage_is_not_a_search_prior():
    state = case()
    assert pm.curated(state)
    assert not pm.curated(state | dict(settings=dict(online=True)))
    assert not pm.curated(state | dict(papers=state["papers"] * 3))
    baseline = ms.select(state["slot_plan"], state["candidates"])
    assert len(baseline) == 2
    rows, n = pm.cover(state, baseline)
    assert n == 3 and len(rows) == 3
    assert {x["paper_id"] for x in rows} == set("abc")


def test_no_unrelated_backfill():
    state = case()
    state["candidates"][-1].update(hits=[], semantic=-7.0)
    selected = ms.select(state["slot_plan"], state["candidates"][:2])
    rows, n = pm.cover(state, selected)
    assert n == 2 and len(rows) == 2


def test_previous_sentence_only_within_block():
    x = dict(premise="It improves the temporal alignment of the two streams.", paper_id="a", evidence_id="p")
    before = "The sampler uses two independent kernels."
    out = pm.contextualize(x, dict(kind="text", text=before + " " + x["premise"]))
    assert out["premise"] == before + " " + x["premise"] and out["contextual"]
    assert pm.contextualize(x, dict(kind="text", text=x["premise"]))["fallback"]


def test_increment_does_not_evict_supported_edit(monkeypatch):
    state = case()
    base = ms.select(state["slot_plan"], state["candidates"])

    def generate(model, role, prompts, *_):
        return ["The authors use adaptive image sampling."] * len(prompts), [dict(output=5)] * len(prompts)

    monkeypatch.setattr(matrix_write.fact_model, "complete", generate)
    items, _ = matrix_write.draft(state["slot_plan"], base, {}, "local")
    state["insights"] = [i | dict(status="supported", edited=True) for i in items]
    state["affected"] = ["c"]
    state["candidates"] = state["candidates"][2:]
    rows, n = pm.cover(state, [])
    assert n == 3
    assert sum(bool(r.get("retained")) for r in rows) == 2
    state["affected"] = ["a", "c"]
    rows, n = pm.cover(state, [])
    assert n == 2 and "a" not in {r["paper_id"] for r in rows}


def test_measurement_is_not_a_refutation():
    alert = dict(claim_id="x", hypothesis="Both systems run at 25 Hz.")
    assert not pm.review([alert], [dict(id="x", passages=["Our system runs at 25 Hz."])])
    assert pm.review([alert], [dict(id="x", passages=["We use variable rates instead of 25 Hz."])])
