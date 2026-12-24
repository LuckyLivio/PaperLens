from research.accuracy import bylines40
from research.accuracy.context import Context


def _paper(pid, by):
    title = "Measuring tides across estuarine waters"
    return {
        "id": pid,
        "title": title,
        "blocks": [
            {"page": 1, "kind": "text", "text": f"Citation: {by} (2024) {title}."}
        ],
    }


def test_identity_requires_complete_list_first_page_and_full_title():
    p = _paper("a", "Silva AB")
    assert not bylines40.labels("What data were used?", [p])
    assert not bylines40.labels("Silvan's study", [p])
    for invalid in (
        p | {"title": p["title"] + " in winter"},
        p | {"year": 2023},
        p | {"blocks": [p["blocks"][0] | {"page": 2}]},
        p | {"blocks": p["blocks"] + _paper("a", "Silva A, Ke B")["blocks"]},
        _paper("a", "Silva A, Dunn T, et al."),
    ):
        assert not bylines40.labels("Silva's methods", [invalid])


def test_same_name_retains_both_studies_and_no_metadata_enters_evidence():
    papers = [_paper("a", "Silva AB"), _paper("b", "Silva A, Patel B")]
    aliases = bylines40.labels("比较Silva的两篇论文", papers)
    assert aliases == {
        "a": "2024, sole author: Silva",
        "b": "2024, authors: Silva, Patel",
    }
    card = {"id": "ev", "paper_id": "a", "page": 5, "text": "A measured quantity."}
    ctx = Context(papers, [card], {"bylines40": aliases})
    assert "sole author: Silva" in ctx.render()
    assert "Patel" not in ctx.render()
    assert ctx.book == {"E1": card}
    assert "Silva" not in Context(papers, [card], {}).render()


def test_plan_label_is_optional_and_preserves_original_paper(monkeypatch):
    from research.accuracy import requests

    calls = []

    def complete(_client, _stage, role, body, _schema, _cap):
        calls.append((role, body))
        return {
            "query": "sampling",
            "kind": "fact",
            "facets": [{"paper": "P1", "query": "protocol", "need": "sampling method"}],
        }

    monkeypatch.setattr(requests, "complete", complete)
    p = _paper("a", "Silva A")
    title = p["title"]
    for on in (False, True):
        plan = requests.from_model(None, "Which method?", [p], atomic=True, byline=on)
        assert "bylines40" not in plan
    assert calls[0] == calls[1]
    plan = requests.from_model(
        None, "Which method did Silva use?", [p], atomic=True, byline=True
    )
    assert plan["bylines40"] == {"a": "2024, sole author: Silva"}
    assert "P1 | 2024, sole author: Silva | " + title in calls[-1][1]
    assert p["title"] == title
    assert plan["sources"] == ["a"]
