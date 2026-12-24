from research.accuracy import pipeline, policy
from research.accuracy.grid40 import _grid
from research.accuracy.layout_regions import Span


def test_segmented_only_for_quantitative_questions():
    grid = policy.Policy(revision=policy.GRID)
    prior = policy.Policy(revision=policy.BANDS)
    for kind in ("fact", "measurement", "calculation", "comparison", "synthesis"):
        before = pipeline.table_options(prior, {"kind": kind})
        after = pipeline.table_options(grid, {"kind": kind})
        assert not before["segmented"]
        assert before["read_tables"] == after["read_tables"] == (kind == "measurement")
        assert after["segmented"] == (kind in ("measurement", "calculation"))


def test_grid_requires_closed_regular_rails():
    title = Span(12, 0, 62, 9, "Table 1. Test")
    rails = {y: [(12, 32), (32, 56), (56, 80)] for y in (10, 20, 30, 40)}
    bars = {x: [(10, 20), (20, 30), (30, 40)] for x in (32, 56)}
    assert _grid(title, rails, bars)
    # A missing separator, a clipped continuation, or a detached title is unsafe.
    assert not _grid(title, rails, bars | {32: [(10, 20), (20, 30)]})
    assert not _grid(title, rails, bars | {32: bars[32] + [(40, 50)]})
    assert not _grid(title, rails | {30: [(12, 29), (29, 56), (56, 80)]}, bars)
    assert not _grid(Span(12, -12, 62, -5, "Table 2. More"), rails, bars)
