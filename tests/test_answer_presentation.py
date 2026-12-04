import hashlib
import json

from paperlens import answer_presentation as answers
from test_app import client, fixture_pdf


def hit(text, index=0):
    return {"paragraph_id": f"p{index}", "text": text, "section_path": ["Methods"],
            "sources": [{"block_id": f"b{index}", "page_index": index, "bbox": [.1, .2, .8, .4]}]}


def test_complete_enumeration_keeps_quote_and_offsets():
    p = hit("📄 Background. The device has three components, shown in Fig. 2: a plate, a lens, and a filter.")
    result = answers.extract("What are the three main components of the device?", [p])
    assert [i["text"] for i in result["items"]] == ["a plate", "a lens", "a filter"]
    for i in result["items"]:
        assert p["text"][i["start"]:i["end"]] == i["quote"]
        assert i["quote"].startswith("The device") and i["rank"] == 1 and i["sources"] == p["sources"]


def test_multiline_list_maps_both_pages_not_unrelated_material():
    rows = [hit("The inspection has two steps:", 0), hit("• Check the voltage.", 1),
            hit("• Record both readings.", 2), hit("Other work followed.", 3)]
    p = {"paragraph_id": "group", "text": "\n".join(r["text"] for r in rows[:3]) + "\n\n" + rows[3]["text"],
         "sources": [r["sources"][0] for r in rows],
         "original_parts": [{"text": r["text"], "source": r["sources"][0]} for r in rows]}
    result = answers.extract("What are the two steps of the inspection?", [p])
    assert [i["text"] for i in result["items"]] == ["Check the voltage.", "Record both readings."]
    assert all(i["sources"] == p["sources"][:3] for i in result["items"])


def test_numeric_extraction_preserves_units_decimal_negation_and_condition():
    p = hit("The voltage did not exceed 3.25 mV when the probe was cooled. This only applies to dry samples.")
    result = answers.extract("How much voltage was measured when the probe was cooled?", [p])
    assert result["items"][0]["quote"] == p["text"]


def test_related_leadin_unknown_and_unattributable_source_are_insufficient():
    for query, text in [("What are the three steps of the protocol?", "The protocol has three steps:"),
                        ("How much power is consumed?", "We describe the system power budget."),
                        ("Which metals conduct electricity?", "The algorithm indexes decimal representations.")]:
        assert answers.extract(query, [hit(text)])["status"] == "insufficient"
    p = hit("The test voltage reached 3.14 volts.")
    p["sources"] += hit("Other.", 1)["sources"]
    assert answers.extract("What voltage was measured?", [p])["status"] == "insufficient"


def test_separate_passages_keep_original_ranks_and_each_source():
    papers = [hit("Current work examines the instruments."), hit("The chamber pressure reached 30 Pa.", 3),
              hit("The furnace temperature reached 500 Kelvin.", 8)]
    def score(query, texts, instruction):
        return [7 if "30 Pa" in s else 6.9 if "500 Kelvin" in s else -7 for s in texts]
    items = answers.extract("What pressure and temperature were measured?", papers, scorer=score)["items"]
    assert {(i["rank"], i["paragraph_id"]) for i in items} == {(2, "p3"), (3, "p8")}
    assert all(i["sources"] == papers[i["rank"] - 1]["sources"] for i in items)


def test_precision_uses_one_bounded_batch_and_can_abstain():
    calls = []
    def reject(query, texts, instruction):
        calls.append(texts)
        return [-12] * len(texts)
    papers = [hit(" ".join(f"The iteration uses a calibration sample with index {j + 30*i}." for j in range(30)), i)
              for i in range(12)]
    result = answers.extract("What calibration source is required?", papers, scorer=reject)
    assert len(calls) == 1 and len(calls[0]) == answers.MAX_SCORED
    assert result["status"] == "insufficient"


def test_ordered_list_periods_soft_wraps_scope_and_incomplete_lists():
    query = "What are the two steps of the inspection?"
    text = "The inspection has two steps:\n1. Test the\n   voltage.\n2. Save the reading."
    assert [i["text"] for i in answers.extract(query, [hit(text)])["items"]] == [
        "Test the\n   voltage.", "Save the reading."]
    limited = "Only when the coil is cold, the inspection uses two steps: measure resistance and record voltage."
    assert [i["text"] for i in answers.extract(query, [hit(limited)])["items"]] == [limited]
    # Wholly unrelated punctuation and a single named step do not complete the list.
    assert answers.extract(query, [hit("The inspection has two steps, as described in our appendix.")])["status"] == "insufficient"
    assert answers.extract("How much power was consumed?", [hit("Power consumption is shown in Fig. 2 [3].")])["status"] == "insufficient"
    quote = "The chamber temperature reached 27.5 K [12]."
    assert answers.extract("What temperature did the chamber reach?", [hit(quote + "Appendix -7")])["items"][0]["quote"] == quote


def test_cache_version_and_extraction_failure_preserve_original_evidence(tmp_path, monkeypatch):
    pdf = fixture_pdf()
    doc_id = hashlib.sha256(pdf).hexdigest()
    passage = hit("The chamber volume was 5.25 cubic metres.") | {"section_id": "s"}
    with client(tmp_path) as api:
        library = api.app.state.library
        path = library.document_json(doc_id)
        path.parent.mkdir()
        path.write_text(json.dumps({"id": doc_id, "paragraphs": [passage], "blocks": [], "parser": {}}))
        assert api.post("/api/documents", files={"file": ("fixture.pdf", pdf, "application/pdf")}).is_success
        query = {"query": "What was the chamber volume?", "method": "bm25", "assembly": False}
        def search():
            response = api.post(f"/api/documents/{doc_id}/search", json=query)
            assert response.is_success
            return response.json()
        first = search()
        assert first["answer"]["items"][0]["quote"] == passage["text"]
        repeated = search()
        assert repeated["cache_hit"] and repeated["stages_ms"]["answer"] == repeated["stages_ms"]["retrieval"] == 0
        monkeypatch.setattr(answers, "VERSION", "new-answer-layer-fixture")
        def fail(*args, **kwargs):
            raise RuntimeError("Synthetic extraction failure")
        with monkeypatch.context() as patch:
            patch.setattr(answers, "extract", fail)
            failed = search()
        assert not failed["cache_hit"] and failed["results"] == first["results"]
        assert failed["answer"]["reason"] == "extraction_error"
        recovered = search()
        assert not recovered["cache_hit"] and recovered["answer"]["version"] == answers.VERSION
