"""Local mechanics only. No held-out questions or weights in unit tests."""

from types import SimpleNamespace

import pytest

from research import binding25 as bind
from research import brief25, compose25, desk25, reading25, referee25
from research import strong_runtime as rt


def test_index_never_promotes_another_document():
    candidates = ["[E1] First.", "[E2] Second."]
    cards = [dict(paper_id=x) for x in ["A", "B", "A"]]
    result, gaps = brief25.patch(
        candidates, "[C1] [E2] Wrong.\n[C2] [E3] Wrong too.\n[E4] Invalid.\nGAP: test", cards
    )
    assert result == candidates and gaps == ["GAP: test"]
    assert brief25.patch(candidates, "[C1] [E3] Revised.\n[C1] [E1] Again.", cards)[0] == [
        "[E3] Revised.",
        candidates[1],
    ]
    assert (
        brief25.patch(candidates, "[C1] [E3] [E2] Unknown.\n[E2] <analysis> unsafe", cards)[0] == candidates
    )


def test_disjoint_groups_and_indices():
    cards = [dict(paper_id=s) for s in "ABCCDAB"]
    assert reading25.lanes(cards) == [[1, 6], [2, 7], [3, 4, 5]]
    assert list(compose25.valid_lines("[E2] other lane\n[E6] also A", [1, 6])) == ["[E6] also A"]
    assert compose25.assemble("[C2]\n[C10]\n[E0] invalid\n[E1] More.", ["A", "B"], 3) == ["B", "[E1] More."]


def test_time_column_bound_to_label_and_units():
    table = "Table 9. Latency (ms) (↓) MethodA 2.56 50.1 MethodB 3.11 61.2"
    assert bind.labelled_time(table, "MethodA latency is 50.1 ms.")[0] == "header"
    assert bind.labelled_time(table, "MethodA latency is 61.2 ms.")[0] == "conflict"
    assert bind.labelled_time(table, "MethodA latency is 2.56 ms.")[0] == "conflict"
    assert not bind.labelled_time(table, "MethodA latency is not 50.1 ms.")
    assert not bind.labelled_time(table, "MethodA training latency is 50.1 ms and accuracy is 3.11.")
    assert not bind.labelled_time(table, "MethodA training latency is 50.1 ms.")
    for ambiguous in ["No named row has 50.1 ms.", "MethodA latency 50.1 s.", "MethodA 50.1 ms and 61.2 ms."]:
        assert bind.labelled_time(table, ambiguous) is None
    assert bind.labelled_time(table.replace("61.2", "50.1"), "MethodA latency is 50.1 ms.") is None
    assert bind.labelled_time(table.replace("3.11", ""), "MethodA latency is 50.1 ms.") is None


def test_detect_column_switch():
    text = "Methods English German SystemX 10.4 9.3 SystemY 10.7 9.8"
    assert not bind.flat_column(text, "SystemX gets 10.4 on English.")
    assert bind.flat_column(text, "SystemX gets 10.4 on German.")[0] == "conflict"
    assert bind.flat_column(text, "SystemX gets 10.4.") is None


def test_structured_table_cells_keep_header():
    e = dict(text="Full table", cells=[["Method", "Recall", "Precision"], ["Torch", 42, 36]])
    assert "Recall=42" in reading25.passage(e)
    assert referee25.table_check(e, "Torch precision is 42")[0] == "conflict"
    assert referee25.table_check(e, "Torch recall is 42")[0] == "match"
    e["cells"].append(["Beta", 21])
    assert reading25.passage(e) == e["text"] and not referee25.table_check(e, "Torch precision is 42")


def test_tables_keep_group_and_cell_units():
    e = dict(
        text="Full table",
        cells=[["Method", "Time"], ["Atlas", "20 ms"], ["Atlas", "20 s"]],
        row_context={"1": "GPU:", "2": "CPU:"},
    )
    assert "CPU: Method=Atlas" in reading25.passage(e)
    assert referee25.table_check(e, "GPU Atlas time was 20 s.")[0] == "conflict"
    assert referee25.table_check(e, "CPU Atlas time was 20 s.")[0] == "match"
    assert referee25.table_check(e, "Atlas time was 20 s.")[0] == "insufficient"


def test_aspect_index_ignores_failed_claims():
    rows = [
        dict(id="a", text="A test of memory consumption", status="supported"),
        dict(id="b", text="Disk space", status="insufficient"),
    ]
    aspects = ["memory consumption", "disk space"]
    index = desk25.coverage(aspects, rows)
    assert index[0]["claim_ids"] == ["a"] and index[1]["state"] == "open"
    assert all(not x["claim_ids"] for x in desk25.coverage(aspects, []))


def test_budget_and_separation(monkeypatch):
    calls = []

    def post(self, path, data, timeout=120):
        if path == "/apply-template":
            return {"prompt": "input"}
        if path == "/tokenize":
            return {"tokens": list(data["content"])}
        calls.append(data["max_tokens"])
        return dict(
            choices=[
                dict(finish_reason="length", message=dict(content="fragment", reasoning_content="internal"))
            ],
            usage=dict(prompt_tokens=5, completion_tokens=data["max_tokens"]),
        )

    monkeypatch.setattr(rt.Client, "post", post)
    meter = compose25.Meter(SimpleNamespace(session=None, url="", load=0.1))
    assert meter.call("A", [], 8000) == ""
    assert meter.call("B", [], 1000) == ""
    assert calls == [5120]
    info = meter.summary()
    assert info["finish"] == "length" and info["output"] == 5120 and info["reasoning_tokens"] == 8
    assert meter.raw_final == [""] and "internal" not in repr(info) and "fragment" not in repr(info)
    assert info["final_tokens"] == 0


@pytest.mark.parametrize("vote", [None, False])
def test_no_repair_after_missing_or_negative_review(vote):
    assert (
        bind.candidate(
            dict(editor=vote), "Results in Table 2 are estimates.", "Results in Table 2 are estimates."
        )
        is None
    )
