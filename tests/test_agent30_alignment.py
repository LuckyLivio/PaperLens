from types import SimpleNamespace
from copy import deepcopy

import pytest

from research.accuracy import alignment, pipeline
from research.accuracy.policy import Policy
from tests.test_agent26_numeric_alignment import entry


@pytest.mark.parametrize("other", [
    entry("Beta", table="t2"),
    entry("Beta", col="Caltech7"),
    entry("Beta", position=2),
    entry("Beta", controls=[{"column": "Steps", "value": "50"}]),
])
def test_production_alignment_rejects_incompatible_sources(other):
    choice = proposal()
    assert alignment.candidate("Compare Alpha and Beta on Scene15", {
        "V1": entry("Alpha"), "V2": other,
    }, choice) == choice


def proposal():
    return {
        "values": [
            {"code": "V1", "metric": "runtime", "setting": "Alpha on Scene15"},
            {"code": "V2", "metric": "runtime", "setting": "Beta on Scene15"},
        ],
        "calculations": [{"codes": ["V1", "V2"], "comparable": True}],
        "missing": "",
    }


@pytest.mark.parametrize("revision,changed", [("accuracy-26a", False), ("accuracy-30a", True)])
def test_workbench_select_numbers_uses_versioned_alignment(monkeypatch, revision, changed):
    choice = proposal()
    before = deepcopy(choice)
    book = {"V1": entry("Alpha"), "V2": entry("Beta")}
    received = []
    monkeypatch.setattr(pipeline.compute, "make_input", lambda *a, **k: ("input", book))
    monkeypatch.setattr(pipeline.compute, "pick", lambda *a, **k: choice)

    def execute(topic, papers, actual_book, actual_choice, writer):
        received.append(actual_choice)
        assert actual_book is book
        return {"computed": 0}

    monkeypatch.setattr(pipeline.compute, "execute", execute)
    report = pipeline.select_numbers(
        SimpleNamespace(name="test"), "Compare Alpha and Beta on Scene15", [], [],
        {"kind": "calculation"}, Policy(revision=revision),
    )
    assert (received[0] != before) is changed
    assert choice == before
    assert report["trials"] == [before]
    if changed:
        assert report["alignment"]["changed"]
        assert received[0]["values"][0]["setting"] == "on scene15"
    else:
        assert "alignment" not in report


def test_does_not_invent_missing_operand():
    choice = proposal()
    choice["values"].pop()
    assert alignment.candidate("Compare Alpha and Beta on Scene15", {
        "V1": entry("Alpha"), "V2": entry("Beta")
    }, choice) == choice


def test_invalid_codes_detects_undeclared_operands():
    from research.accuracy.compute import invalid_codes
    choice = proposal()
    choice["values"] = [{"code": "V1", "metric": "runtime", "setting": "Alpha"}]
    assert invalid_codes(choice, {"V1": entry("Alpha"), "V2": entry("Beta")}) == ("V2",)
def test_profile_change_invalidates_workbench_fingerprint():
    from research.desk26 import identity
    state = {"topic": "Compare methods", "settings": {"model": False, "adaptive": False}}
    paper = {"id": "p1", "version": 1, "title": "Example", "abstract": "Evidence"}
    assert identity(state, Policy(), paper) != identity(
        state, Policy(revision="accuracy-26a"), paper
    )


def test_saved_legacy_profile_remains_explicitly_reproducible():
    from research.accuracy.policy import selected
    old = Policy(revision="accuracy-26a").payload()
    assert selected({"profile26": old}).payload() == old
    assert selected({"accuracy_profile": "accuracy-30a"}).revision == "accuracy-30a"
    assert selected({}).revision == "accuracy-30a"


def test_default_profile_is_versioned_and_legacy_is_preserved():
    assert Policy().revision == "accuracy-30a"
    assert Policy(revision="accuracy-26a").revision == "accuracy-26a"
    with pytest.raises(ValueError):
        Policy(revision="unknown")
