"""CPU integration checks. Only development questions are passed to the graph."""
import pytest

from .data import cases, inputs
from .metrics import canonical
from research.engine import evaluate_task


@pytest.mark.parametrize("case", list(cases("dev")), ids=lambda case: case["id"])
def test_increment_and_reopen(case):
    topic, papers = inputs(case)
    one = evaluate_task(topic, papers[:1], "no_rank")
    added = evaluate_task(topic, papers, "no_rank", one)
    full = evaluate_task(topic, papers, "no_rank")
    assert len(added["changed"]) == 1
    assert canonical({"result": added}) == canonical({"result": full})
    assert added["sections"][0] == one["sections"][0]
    repeat = evaluate_task(topic, papers, "no_rank", added)
    assert repeat["changed"] == []
    assert repeat["budget"]["calls"] == 0
    assert repeat["budget"]["tokens"] == 0
    assert repeat["budget"]["retries"] <= 1


def test_remove_and_change_source():
    topic, papers = inputs(next(cases("dev")))
    full = evaluate_task(topic, papers, "no_rank")
    removed = evaluate_task(topic, papers[1:], "no_rank", full)
    assert len(removed["sections"]) == 1
    assert removed["sections"][0] == full["sections"][1]
    assert all(c["paper_id"] == papers[1]["id"] for c in removed["claims"] + removed["evidence"])
    changed = [papers[0] | {"abstract": ""}, papers[1]]
    revised = evaluate_task(topic, changed, "no_rank", full)
    assert revised["changed"] == [full["sections"][0]["id"]]
    assert revised["sections"][0]["version"] > full["sections"][0]["version"]
    assert revised["sections"][1] == full["sections"][1]
    first = [c for c in revised["claims"] if c["paper_id"] == papers[0]["id"]]
    assert first and all(c["status"] == "insufficient" for c in first)
