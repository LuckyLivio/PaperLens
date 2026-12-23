"""CPU-only tests for the restart audit. The HTTP/GPU exercise is scripts.agent_recovery --quality."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts.agent_recovery import check_resume, check_selection


@pytest.fixture
def restart():
    def trace(node, tokens=0):
        return {"node": node, "run_id": "r", "tokens": tokens, "at": "", "ms": 0}

    before = {
        "id": "p",
        "run_id": "r",
        "topic": "question",
        "settings": {"quality": True},
        "status": "running",
        "budget": {"tokens": 13, "completion_tokens": 2},
        "trace": [trace("planner"), trace("retrieval"), trace("evidence_agent"), trace("analysis_agent", 13)],
    }
    picks = [{"reused": False, "usage": {"input": 11, "output": 2}, "index": [0]}]
    ledger = [{"id": "atom", "paper_id": "paper", "evidence_id": "e", "premise": "sentence"}]
    snapshot = SimpleNamespace(
        config={"configurable": {"checkpoint_id": "c1"}},
        next=("writing",),
        values={
            "id": "p",
            "run_id": "r",
            "table_mode": False,
            "local_name": "local",
            "budget": deepcopy(before["budget"]),
            "phase": {"picks": picks, "ledger": ledger},
            "chosen_pointers": deepcopy(picks),
        },
    )
    prior = {"chunks": 1, "chunk_versions_sha256": "h", "revisions": [], "checkpoints": ["c1"]}
    final = deepcopy(before) | {
        "history": [{"run_id": "r"}],
        "status": "completed",
        "rounds": [{}],
        "budget": {"tokens": 34, "completion_tokens": 10, "retries": 0},
        "chosen_pointers": deepcopy(picks),
        "evidence": [{"id": "e", "paper_id": "paper", "text": "one sentence"}],
        "insights": [
            {
                "id": "a",
                "atom_id": "atom",
                "dependencies": ["paper"],
                "evidence_ids": ["e"],
                "passages": ["sentence"],
                "usage": {"input": 13, "output": 8},
            },
            {"id": "missing", "origin": "gap", "evidence_ids": []},
        ],
    }
    final["trace"].extend(
        [
            trace("recovery"),
            trace("writing", 21),
            trace("verification"),
            trace("supervisor"),
            trace("visualization"),
        ]
    )
    after = prior | {"revisions": ["r"], "checkpoints": ["c1", "c2"]}
    return before, snapshot, prior, final, after


def test_same_selections_and_exactly_once_usage(restart):
    check_selection(*restart[:3])
    summary = check_resume(*restart)
    assert summary["analysis_tokens"] == 13
    assert summary["writing_tokens"] == 21
    assert summary["tokens"] == 34
    assert summary["generated"] == 10
    assert summary["atom_ids"] == ["atom"]
    assert "passages" not in summary["insights"][0]


@pytest.mark.parametrize("fault", ["not_committed", "late", "no_atoms", "fallback", "no_tokens", "stale"])
def test_reject_uncommitted_or_bypassed_analysis(restart, fault):
    before, snapshot, prior, *_ = restart
    if fault == "not_committed":
        prior["checkpoints"].clear()
    elif fault == "late":
        snapshot.next = ("verification",)
    elif fault == "no_atoms":
        snapshot.values["phase"]["ledger"].clear()
    elif fault == "fallback":
        for pick in (snapshot.values["phase"]["picks"][0], snapshot.values["chosen_pointers"][0]):
            pick["fallback"] = True
    elif fault == "no_tokens":
        before["trace"][-1]["tokens"] = 0
    elif fault == "stale":
        snapshot.values["budget"]["tokens"] -= 1
    with pytest.raises(AssertionError):
        check_selection(before, snapshot, prior)


@pytest.mark.parametrize(
    "fault",
    [
        "replay",
        "starting_over",
        "charged_twice",
        "lost_generation",
        "rewritten",
        "duplicate_revision",
        "replaced_checkpoints",
        "changed_pointers",
        "missing_atom",
        "duplicate_atom",
        "wrong_paper",
        "wrong_sentence",
        "wrong_run",
    ],
)
def test_reject_replay_and_lost_attribution(restart, fault):
    _, _, _, final, after = restart
    if fault == "replay":
        final["trace"].insert(5, final["trace"][3])
    elif fault == "starting_over":
        final["trace"] = final["trace"][4:]
    elif fault == "charged_twice":
        final["budget"]["tokens"] += 13
    elif fault == "lost_generation":
        final["budget"]["completion_tokens"] -= 2
    elif fault == "rewritten":
        after["chunk_versions_sha256"] = "new"
    elif fault == "duplicate_revision":
        after["revisions"].append("r")
    elif fault == "replaced_checkpoints":
        after["checkpoints"].remove("c1")
    elif fault == "changed_pointers":
        final["chosen_pointers"][0]["index"] = [1]
    elif fault == "missing_atom":
        final["insights"].pop(0)
    elif fault == "duplicate_atom":
        final["insights"].append(final["insights"][0])
    elif fault == "wrong_paper":
        final["evidence"][0]["paper_id"] = "other"
    elif fault == "wrong_sentence":
        final["evidence"][0]["text"] = "other"
    elif fault == "wrong_run":
        final["trace"][5]["run_id"] = "other"
    with pytest.raises(AssertionError):
        check_resume(*restart)
