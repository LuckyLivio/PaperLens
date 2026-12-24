"""Aggregate export must fail closed on anything other than complete integer counts."""

import pytest

from scripts.publish40 import BLOCKED, MAIN, portable


def synthetic():
    row = dict.fromkeys(MAIN, 0) | {"questions": 20}
    summary = {
        "total": row,
        "by_kind": {"fixture": row.copy()},
        "mean_task_seconds": None,
        "timed_questions": 0,
        "max_sampled_mib": 0,
    }
    blocked = {
        "questions": 20,
        "totals": dict.fromkeys(BLOCKED, 0),
        "records": ["private"],
    }
    return summary, blocked


def test_only_aggregate_fields_leave_local_review():
    summary, blocked = synthetic()
    summary["candidate_answers"] = ["private"]
    result = portable(summary, blocked)
    assert "private" not in str(result)
    summary["total"]["text"] = "private"
    with pytest.raises(ValueError, match="Unexpected"):
        portable(summary, blocked)


def test_changed_denominators_and_counts_are_rejected():
    summary, blocked = synthetic()
    blocked["questions"] = 19
    with pytest.raises(ValueError, match="cohort"):
        portable(summary, blocked)
    blocked["questions"] = 20
    summary["by_kind"]["fixture"]["complete"] = 1
    with pytest.raises(ValueError, match="sum"):
        portable(summary, blocked)
    summary["by_kind"]["fixture"]["complete"] = True
    with pytest.raises(ValueError, match="Unexpected"):
        portable(summary, blocked)
