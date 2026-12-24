from research.accuracy.alignment import shared_setting
from tests.test_agent26_numeric_alignment import entry


def test_author_annotation_is_not_fixed_condition():
    a, b = entry("Alpha"), entry("Beta (ours)")
    picks = [
        {"metric": "ECE", "setting": "Alpha on Scene15"},
        {"metric": "ECE", "setting": "Beta (ours) on Scene15"},
    ]
    assert (
        shared_setting(
            "Compare Alpha and Beta (ours) on Scene15", [a, b], picks, hierarchical=True
        )
        == "on scene15"
    )


def test_parent_axis_can_change_when_explicitly_requested():
    a, b = entry("Alpha"), entry("Beta")
    for e, parent in ((a, "Alpha"), (b, "Beta")):
        e.cell["row_headers"] = [{"text": parent}, {"text": "Solver"}]
    picks = [
        {"metric": "FID", "setting": "Alpha on Scene15"},
        {"metric": "FID", "setting": "Beta on Scene15"},
    ]
    assert (
        shared_setting(
            "Compare Alpha and Beta on Scene15", [a, b], picks, hierarchical=True
        )
        == "on scene15"
    )
    assert shared_setting("Compare Alpha and Beta on Scene15", [a, b], picks) is None
    b.cell["row_headers"][1]["text"] = "Different solver"
    assert (
        shared_setting(
            "Compare Alpha and Beta on Scene15", [a, b], picks, hierarchical=True
        )
        is None
    )


def test_numeric_parenthetical_condition_is_not_discarded():
    a, b = entry("Alpha (10 steps)"), entry("Alpha (20 steps)")
    picks = [
        {"metric": "FID", "setting": "Alpha (10 steps) on Scene15"},
        {"metric": "FID", "setting": "Alpha (20 steps) on Scene15"},
    ]
    assert (
        shared_setting("Compare Alpha on Scene15", [a, b], picks, hierarchical=True)
        is None
    )
