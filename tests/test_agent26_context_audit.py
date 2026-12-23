import pytest

from eval26.context_audit import compare_hits


def test_compares_unique_facts_and_preserves_losses_and_gains():
    links = {"a": [0, 1], "b": [0], "c": [2], "d": []}
    assert compare_hits(links, ["a", "b"], ["b", "c", "d"]) == {
        "shortlist": [0, 1],
        "context": [0, 2],
        "lost": [1],
        "added": [2],
    }


def test_unknown_card_is_not_silently_dropped():
    with pytest.raises(KeyError):
        compare_hits({"a": [0]}, ["a"], ["unknown"])


def test_missing_context_is_not_measured_as_a_loss():
    assert compare_hits({"a": [0]}, ["a"], None) == {
        "shortlist": [0],
        "context": None,
        "lost": None,
        "added": None,
    }
